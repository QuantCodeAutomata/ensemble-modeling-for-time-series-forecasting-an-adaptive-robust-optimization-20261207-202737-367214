"""Common evaluation protocol (Section 5): fit on train, select on validation RMSE, refit/replay
on train+validation, evaluate the test segment once.

Targets and members are standardised by the target mean/std of the fitting segment (train for
selection, train+validation for the final run); metrics are reported on the raw scale.
"""
import numpy as np

from src import config
from src.adaptive_ridge import adaptive_ridge_predict
from src.baselines import (predict_discounted_ridge, predict_fixed_share, predict_gbrt, predict_hedge,
                           predict_mean, predict_pa, predict_ridge, predict_rls, predict_rolling_ridge,
                           predict_tree, predict_windowed_ewa)
from src.metrics import compute_metrics, rmse
from src.stackers import ade_grid_predict, gate_predict


def split_indices(n_pre: int, n_test: int, n_train: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronological train / validation / test index arrays; train gets a 2:1 share of n_pre by default."""
    if n_train is None:
        n_train = max(config.MIN_TRAIN, int(round(config.TRAIN_VAL_RATIO * n_pre)))
    idx = np.arange(n_pre + n_test)
    return idx[:n_train], idx[n_train:n_pre], idx[n_pre:]


def scale_for_split(X: np.ndarray, y: np.ndarray, fit_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Standardise with the target mean/std of fit_idx; prepend the constant member (column 0 = 1)."""
    mu, sigma = float(y[fit_idx].mean()), float(y[fit_idx].std(ddof=1))
    assert sigma > 0
    Xs = np.hstack([np.ones((len(y), 1)), (X - mu) / sigma])
    return Xs, (y - mu) / sigma, mu, sigma


def _grid(*axes) -> list[tuple]:
    out = [()]
    for ax in axes:
        out = [c + (a,) for c in out for a in ax]
    return out


def _online_methods(delay: int = 0) -> dict:
    """name -> (configs, fn(X, y, cfg) -> predictions for every t)."""
    return {
        "ewa_window": ([(w,) for w in config.EWA_WINDOW_GRID], lambda X, y, c: predict_windowed_ewa(X, y, c[0], delay)),
        "hedge": ([(e,) for e in config.HEDGE_ETA_GRID], lambda X, y, c: predict_hedge(X, y, c[0])),
        "fixed_share": (_grid(config.FS_ETA_GRID, config.FS_ALPHA_GRID),
                        lambda X, y, c: predict_fixed_share(X, y, c[0], c[1])),
        "pa": (_grid(config.PA_EPS_GRID, config.PA_C_GRID), lambda X, y, c: predict_pa(X, y, c[0], c[1], delay)),
        "rls": ([(f,) for f in config.RLS_FORGET_GRID], lambda X, y, c: predict_rls(X, y, c[0])),
    }


def _batch_methods() -> dict:
    """name -> (configs, fn(X, y, fit_idx, eval_idx, cfg) -> predictions on eval_idx)."""
    return {
        "ridge": ([(r,) for r in config.RIDGE_REG_GRID], lambda X, y, f, e, c: predict_ridge(X, y, f, e, c[0])),
        "ridge_rolling": (_grid(config.ROLLING_W_GRID, config.ROLLING_REG_GRID),
                          lambda X, y, f, e, c: predict_rolling_ridge(X, y, e, c[0], c[1])),
        "ridge_discounted": (_grid(config.DISC_GAMMA_GRID, config.DISC_REG_GRID),
                             lambda X, y, f, e, c: predict_discounted_ridge(X, y, f, e, c[0], c[1])),
        "tree": ([(d,) for d in config.TREE_DEPTH_GRID], lambda X, y, f, e, c: predict_tree(X, y, f, e, c[0])),
        "gbrt": (_grid(config.GBRT_DEPTH_GRID, config.GBRT_LR_GRID),
                 lambda X, y, f, e, c: predict_gbrt(X, y, f, e, c[0], c[1])),
    }


def evaluate_methods(X: np.ndarray, y: np.ndarray, n_train: int, n_val: int, n_test: int,
                     methods: list[str], tau_grid: list[int] | None = None,
                     lambda_grid: list[float] | None = None, delay: int = 0,
                     overrides: dict[str, list[tuple]] | None = None) -> dict[str, dict]:
    """Run `methods` under the common protocol on one realization.

    X is (T, m) raw member forecasts, y is (T,); the first n_train rows train, the next n_val
    validate and the next n_test test. Returns {method: {"metrics": {...}, "cfg": selected
    configuration, "val_rmse": raw-scale validation RMSE of the selection, "pred": test predictions}}.
    Methods: adaptive_ridge, mean, best_member_hindsight, best_member_val, ewa_window, hedge,
    fixed_share, pa, rls, ridge, ridge_rolling, ridge_discounted, tree, gbrt, gate, ade.
    `overrides` replaces the configuration grid of a method (tuples of its hyperparameters); `delay` is the
    number of extra steps before an outcome becomes available for error histories.
    """
    tau_grid = config.AR_TAU_GRID if tau_grid is None else tau_grid
    lambda_grid = config.AR_LAMBDA_GRID if lambda_grid is None else lambda_grid
    n_pre = n_train + n_val
    assert len(y) >= n_pre + n_test and X.shape[0] == len(y)
    train, val, test = np.arange(n_train), np.arange(n_train, n_pre), np.arange(n_pre, n_pre + n_test)
    trainval = np.arange(n_pre)
    Xv, yv, mu_v, sg_v = scale_for_split(X, y, train)
    Xt, yt, mu_t, sg_t = scale_for_split(X, y, trainval)
    y_test = y[test]
    out: dict[str, dict] = {}

    def record(name: str, pred_scaled: np.ndarray, cfg, val_score: float) -> None:
        pred = pred_scaled * sg_t + mu_t
        out[name] = {"metrics": compute_metrics(pred, y_test), "cfg": cfg,
                     "val_rmse": val_score * sg_v, "pred": pred}

    def select(cfgs: list, val_fn) -> tuple:
        scores = [rmse(val_fn(c), yv[val]) for c in cfgs]
        i = int(np.argmin(scores))
        return cfgs[i], scores[i]

    online, batch = _online_methods(delay), _batch_methods()
    delayed_ok = {"ewa_window", "pa", "mean", "ridge", "best_member_hindsight", "best_member_val", "adaptive_ridge",
                  "gate", "ade"}
    if delay and not set(methods) <= delayed_ok:
        raise ValueError(f"delay > 0 is not implemented for {sorted(set(methods) - delayed_ok)}")
    for name, cfgs in (overrides or {}).items():
        table = online if name in online else batch
        table[name] = (cfgs, table[name][1])
    m = X.shape[1]
    for name in methods:
        if name == "mean":
            record(name, predict_mean(Xt)[test], "-", rmse(predict_mean(Xv)[val], yv[val]))
        elif name == "best_member_hindsight":
            k = int(np.argmin([rmse(X[test, j], y_test) for j in range(m)]))
            out[name] = {"metrics": compute_metrics(X[test, k], y_test), "cfg": k, "val_rmse": rmse(X[val, k], y[val]),
                         "pred": X[test, k]}
        elif name == "best_member_val":
            cfg, sc = select(list(range(1, m + 1)), lambda k: Xv[val, k])
            record(name, Xt[test, cfg], cfg, sc)
        elif name == "adaptive_ridge":
            best = (np.inf, None)
            for tau in tau_grid:
                p = adaptive_ridge_predict(Xv, yv, train, val, tau, lambda_grid, delay)
                for j, lam in enumerate(lambda_grid):
                    sc = rmse(p[j], yv[val])
                    if sc < best[0]:
                        best = (sc, (tau, lam))
            tau, lam = best[1]
            pt = adaptive_ridge_predict(Xt, yt, trainval, test, tau, [lam], delay)[0]
            record(name, pt, best[1], best[0])
        elif name in online:
            cfgs, fn = online[name]
            pv_cache = {}
            cfg, sc = select(cfgs, lambda c: pv_cache.setdefault(c, fn(Xv, yv, c))[val])
            record(name, fn(Xt, yt, cfg)[test], cfg, sc)
        elif name in batch:
            cfgs, fn = batch[name]
            cfg, sc = select(cfgs, lambda c: fn(Xv, yv, train, val, c))
            record(name, fn(Xt, yt, trainval, test, cfg), cfg, sc)
        elif name == "gate":
            cfgs = _grid(config.GATE_TAU_GRID, config.GATE_REG_GRID)
            cfg, sc = select(cfgs, lambda c: gate_predict(Xv, yv, train, val, c[0], c[1], delay))
            record(name, gate_predict(Xt, yt, trainval, test, cfg[0], cfg[1], delay), cfg, sc)
        elif name == "ade":
            cfgs, pv = ade_grid_predict(Xv, yv, train, val, delay)
            i = int(np.argmin([rmse(p, yv[val]) for p in pv]))
            _, pt = ade_grid_predict(Xt, yt, trainval, test, delay, only=cfgs[i])
            record(name, pt[0], cfgs[i], rmse(pv[i], yv[val]))
        else:
            raise ValueError(f"unknown method {name}")
    return out
