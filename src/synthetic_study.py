"""Shared pipeline for the synthetic studies: generate, evaluate under the common protocol, aggregate."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from data.generate_synthetic import generate_scenario
from src import config
from src.adaptive_ridge import adaptive_ridge_predict
from src.metrics import compute_metrics, rmse
from src.protocol import evaluate_methods, scale_for_split

METRIC_NAMES = ["MAE", "RMSE", "MAPE", "CVAR_05", "CVAR_15"]


def make_realization(scenario: str, seed: int, n_pre: int = config.N_TRAIN + config.N_VAL,
                     m: int = config.N_MEMBERS, corr: float = 0.0,
                     drift: float = config.DRIFT_BIAS_STD) -> tuple[np.ndarray, np.ndarray]:
    """Series of length T = 4000 (so t/T in the drift is unchanged); the last n_pre + N_TEST steps are
    used, i.e. the test segment is identical for every history length."""
    X, y = generate_scenario(scenario, m=m, seed=seed, corr=corr, sigma_drift=drift, s_drift=drift)
    n = n_pre + config.N_TEST
    return X[-n:], y[-n:]


def split_sizes(n_pre: int) -> tuple[int, int]:
    """2:1 chronological train/validation split of the pre-test history."""
    n_train = max(config.MIN_TRAIN, int(round(config.TRAIN_VAL_RATIO * n_pre)))
    return n_train, n_pre - n_train


def run_realization(scenario: str, seed: int, methods: list[str], n_pre: int = config.N_TRAIN + config.N_VAL,
                    m: int = config.N_MEMBERS, corr: float = 0.0, drift: float = config.DRIFT_BIAS_STD,
                    tau_grid: list[int] | None = None, lambda_grid: list[float] | None = None) -> list[dict]:
    """One seed of one configuration; returns one record per method (metrics, selected cfg)."""
    X, y = make_realization(scenario, seed, n_pre, m, corr, drift)
    n_train, n_val = split_sizes(n_pre)
    res = evaluate_methods(X, y, n_train, n_val, config.N_TEST, methods, tau_grid, lambda_grid)
    return [{"seed": seed, "method": k, "cfg": str(v["cfg"]), **v["metrics"]} for k, v in res.items()]


def run_grid(jobs: list[dict], n_jobs: int = 4) -> pd.DataFrame:
    """Run jobs (kwargs of run_realization plus a `label` dict of configuration columns) in parallel."""
    def one(job: dict) -> list[dict]:
        job = dict(job)
        label = job.pop("label")
        return [{**label, **r} for r in run_realization(**job)]
    out = Parallel(n_jobs=n_jobs)(delayed(one)(j) for j in jobs)
    return pd.DataFrame([r for rs in out for r in rs])


def summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean and std over seeds of every metric, per configuration keys x method."""
    g = df.groupby(keys + ["method"])[METRIC_NAMES]
    mean, std = g.mean().add_suffix("_mean"), g.std(ddof=1).add_suffix("_std")
    return pd.concat([mean, std], axis=1).reset_index()


def paired_tests(df: pd.DataFrame, group_cols: list[str], a: str = "adaptive_ridge",
                 b: str = "ridge_rolling") -> pd.DataFrame:
    """Per group: wins of a over b (ratio of test RMSE < 1), two-sided paired Wilcoxon p-value, and
    Holm-adjusted p-value across groups."""
    rows = []
    for key, g in df.groupby(group_cols, sort=False):
        pa = g[g.method == a].set_index("seed")["RMSE"].sort_index()
        pb = g[g.method == b].set_index("seed")["RMSE"].sort_index()
        ratio = pa / pb
        rows.append({**dict(zip(group_cols, key if isinstance(key, tuple) else (key,))),
                     "wins": int((ratio < 1).sum()), "n_seeds": len(ratio), "mean_ratio": float(ratio.mean()),
                     "p_value": float(wilcoxon(pa, pb, alternative="two-sided").pvalue),
                     "diff_std": float((pa - pb).std(ddof=1))})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p_value"], method="holm")[1]
    return out


def adaptive_ridge_surface(X: np.ndarray, y: np.ndarray, n_train: int, n_val: int, n_test: int,
                           taus: list[int], lambdas: list[float]) -> dict:
    """Validation (fit on train) and test (fit on train+val) RMSE of Adaptive Ridge for every fixed
    (tau, lambda), plus the configuration selected on validation (Table 10 diagnostic)."""
    n_pre = n_train + n_val
    train, val, test = np.arange(n_train), np.arange(n_train, n_pre), np.arange(n_pre, n_pre + n_test)
    Xv, yv, _, sg_v = scale_for_split(X, y, train)
    Xt, yt, mu_t, sg_t = scale_for_split(X, y, np.arange(n_pre))
    val_rmse, test_rmse = np.empty((len(taus), len(lambdas))), np.empty((len(taus), len(lambdas)))
    for i, tau in enumerate(taus):
        pv = adaptive_ridge_predict(Xv, yv, train, val, tau, lambdas)
        pt = adaptive_ridge_predict(Xt, yt, np.arange(n_pre), test, tau, lambdas)
        for j in range(len(lambdas)):
            val_rmse[i, j] = rmse(pv[j], yv[val])
            test_rmse[i, j] = rmse(pt[j] * sg_t + mu_t, y[test])
    i, j = np.unravel_index(np.argmin(val_rmse), val_rmse.shape)
    return {"val_rmse": val_rmse, "test_rmse": test_rmse, "selected": (i, j)}
