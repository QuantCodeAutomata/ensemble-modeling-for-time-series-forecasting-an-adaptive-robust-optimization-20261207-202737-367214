"""Forecast accuracy metrics of Section 5 (MAE, RMSE, MAPE, CVaR)."""
import numpy as np


def cvar(abs_err: np.ndarray, alpha: float) -> float:
    """Rockafellar-Uryasev CVaR_alpha = min_zeta zeta + sum max(0, e - zeta) / (alpha n).

    The minimiser is the ceil(alpha n)-th largest absolute error, so the minimum is
    evaluated exactly at that order statistic.
    """
    assert 0 < alpha <= 1
    n = len(abs_err)
    k = max(1, int(np.ceil(alpha * n - 1e-12)))
    zeta = np.sort(abs_err)[::-1][k - 1]
    return float(zeta + np.maximum(abs_err - zeta, 0.0).sum() / (alpha * n))


def compute_metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, MAPE (%), CVaR 5% and CVaR 15% of absolute errors |y - pred|."""
    err = np.abs(np.asarray(y, float) - np.asarray(pred, float))
    denom = np.maximum(np.abs(y), np.sqrt(np.finfo(float).eps))
    return {
        "MAE": float(err.mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAPE": float(100.0 * (err / denom).mean()),
        "CVAR_05": cvar(err, 0.05),
        "CVAR_15": cvar(err, 0.15),
    }


def rmse(pred: np.ndarray, y: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(y)) ** 2)))
