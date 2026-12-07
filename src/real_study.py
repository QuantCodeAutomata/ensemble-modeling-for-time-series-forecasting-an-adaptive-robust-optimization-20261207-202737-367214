"""Core ensemble comparison on real member forecasts (Section 6, Table 6 methods, Appendix C.1 grids)."""
import numpy as np
import pandas as pd

from src import config
from src.metrics import compute_metrics
from src.protocol import evaluate_methods

ROW_NAMES = {
    "best_member_hindsight": "Best model in hindsight",
    "mean": "Ensemble mean",
    "ewa_window": "Windowed EWA",
    "pa": "Passive-Aggressive",
    "ridge": "Ridge",
    "adaptive_ridge": "Adaptive Ridge",
}


def split_counts(n: int, fractions: tuple[float, float, float]) -> tuple[int, int, int]:
    """Chronological train/validation/test sizes from fractions (test takes the remainder)."""
    n_train, n_val = int(round(fractions[0] * n)), int(round(fractions[1] * n))
    return n_train, n_val, n - n_train - n_val


def run_core_methods(X: np.ndarray, y: np.ndarray, counts: tuple[int, int, int], delay: int = 0,
                     benchmarks: dict[str, np.ndarray] | None = None) -> tuple[pd.DataFrame, dict]:
    """Run the Table 6 methods on member forecasts X (T, m) and targets y; return the test metric table.

    Grids follow Appendix C.1: regularization / PA epsilon in REAL_REG_GRID, windows 1..10.
    `benchmarks` maps a name to a full-length forecast series evaluated on the test segment as is.
    """
    n_train, n_val, n_test = counts
    overrides = {
        "ewa_window": [(w,) for w in config.REAL_TAU_GRID],
        "pa": [(e, c) for e in config.REAL_REG_GRID for c in config.REAL_PA_C_GRID],
        "ridge": [(r,) for r in config.REAL_REG_GRID],
    }
    res = evaluate_methods(X, y, n_train, n_val, n_test, list(ROW_NAMES), tau_grid=config.REAL_TAU_GRID,
                           lambda_grid=config.REAL_REG_GRID, delay=delay, overrides=overrides)
    rows = {ROW_NAMES[k]: v["metrics"] for k, v in res.items()}
    test = slice(n_train + n_val, n_train + n_val + n_test)
    for name, series in (benchmarks or {}).items():
        rows[name] = compute_metrics(series[test], y[test])
    table = pd.DataFrame(rows).T[["MAE", "RMSE", "MAPE", "CVAR_05", "CVAR_15"]]
    return table, {ROW_NAMES[k]: v["cfg"] for k, v in res.items()}


def improvement(table: pd.DataFrame, new: str, ref: str) -> pd.Series:
    """Percentage reduction of each metric of `new` relative to `ref`."""
    return 100.0 * (1.0 - table.loc[new] / table.loc[ref])
