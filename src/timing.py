"""Runtime measurement (Appendix D): per-phase timing of the closed-form pipelines and the
solver-based Adaptive Ridge training problem."""
import time
from typing import Callable

import cvxpy as cp
import numpy as np

from src import config
from src.adaptive_ridge import adaptive_ridge_predict, error_information
from src.baselines import (predict_fixed_share, predict_gbrt, predict_hedge, predict_pa, predict_rls,
                           predict_rolling_ridge, predict_windowed_ewa)
from src.protocol import _grid, evaluate_methods, scale_for_split
from src.stackers import ade_grid_predict, gate_predict


def median_time(fn: Callable[[], object], repetitions: int = config.EXP6_REPETITIONS) -> float:
    """Median wall-clock seconds of fn over `repetitions` calls after one untimed warm-up call."""
    fn()
    times = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def phase_callables(name: str, X: np.ndarray, y: np.ndarray, n_train: int, n_val: int, n_test: int, cfg) -> dict:
    """Callables for the three phases of one method: 'validation' (whole grid fitted on train, predicted on
    validation), 'refit' (selected configuration refitted/replayed on train+validation) and 'test' (one
    predict-then-update pass over the test segment, excluding the refit). Rolling ridge has no refit phase."""
    n_pre = n_train + n_val
    train, val = np.arange(n_train), np.arange(n_train, n_pre)
    test, one = np.arange(n_pre, n_pre + n_test), np.array([n_pre])
    Xv, yv, _, _ = scale_for_split(X, y, train)
    Xt, yt, _, _ = scale_for_split(X, y, np.arange(n_pre))
    fit = np.arange(n_pre)
    online = {
        "pa": (_grid(config.PA_EPS_GRID, config.PA_C_GRID), lambda A, b, c: predict_pa(A, b, c[0], c[1])),
        "rls": ([(f,) for f in config.RLS_FORGET_GRID], lambda A, b, c: predict_rls(A, b, c[0])),
        "ewa_window": ([(w,) for w in config.EWA_WINDOW_GRID], lambda A, b, c: predict_windowed_ewa(A, b, c[0])),
        "hedge": ([(e,) for e in config.HEDGE_ETA_GRID], lambda A, b, c: predict_hedge(A, b, c[0])),
        "fixed_share": (_grid(config.FS_ETA_GRID, config.FS_ALPHA_GRID),
                        lambda A, b, c: predict_fixed_share(A, b, c[0], c[1])),
    }
    if name in online:
        grid, fn = online[name]
        return {"validation": lambda: [fn(Xv[:n_pre], yv[:n_pre], c) for c in grid],
                "refit": lambda: fn(Xt[:n_pre], yt[:n_pre], cfg),
                "test": lambda: fn(Xt, yt, cfg)}  # replay + test; the refit time is subtracted by the caller
    if name == "adaptive_ridge":
        return {"validation": lambda: [adaptive_ridge_predict(Xv, yv, train, val, t, config.AR_LAMBDA_GRID)
                                       for t in config.AR_TAU_GRID],
                "refit": lambda: adaptive_ridge_predict(Xt, yt, fit, one, cfg[0], [cfg[1]]),
                "test": lambda: adaptive_ridge_predict(Xt, yt, fit, test, cfg[0], [cfg[1]])}
    if name == "ridge_rolling":
        grid = _grid(config.ROLLING_W_GRID, config.ROLLING_REG_GRID)
        return {"validation": lambda: [predict_rolling_ridge(Xv, yv, val, c[0], c[1]) for c in grid],
                "refit": None, "test": lambda: predict_rolling_ridge(Xt, yt, test, cfg[0], cfg[1])}
    if name == "gate":
        grid = _grid(config.GATE_TAU_GRID, config.GATE_REG_GRID)
        return {"validation": lambda: [gate_predict(Xv, yv, train, val, c[0], c[1]) for c in grid],
                "refit": lambda: gate_predict(Xt, yt, fit, one, cfg[0], cfg[1]),
                "test": lambda: gate_predict(Xt, yt, fit, test, cfg[0], cfg[1])}
    if name == "ade":
        return {"validation": lambda: ade_grid_predict(Xv, yv, train, val),
                "refit": lambda: ade_grid_predict(Xt, yt, fit, one, only=cfg),
                "test": lambda: ade_grid_predict(Xt, yt, fit, test, only=cfg)}
    if name == "gbrt":
        grid = _grid(config.GBRT_DEPTH_GRID, config.GBRT_LR_GRID)
        return {"validation": lambda: [predict_gbrt(Xv, yv, train, val, c[0], c[1]) for c in grid],
                "refit": lambda: predict_gbrt(Xt, yt, fit, one, cfg[0], cfg[1]),
                "test": lambda: predict_gbrt(Xt, yt, fit, test, cfg[0], cfg[1])}
    raise ValueError(name)


def time_method(name: str, X: np.ndarray, y: np.ndarray, n_train: int, n_val: int, n_test: int) -> dict:
    """Median seconds of the validation, refit and test phases and their total for one method."""
    cfg = evaluate_methods(X, y, n_train, n_val, n_test, [name])[name]["cfg"]
    ph = phase_callables(name, X, y, n_train, n_val, n_test, cfg)
    t_val = median_time(ph["validation"])
    t_refit = median_time(ph["refit"]) if ph["refit"] else float("nan")
    t_test = median_time(ph["test"])
    if ph["refit"]:
        t_test = max(t_test - t_refit, 0.0)  # the test callable replays / refits on train+validation first
    return {"validation": t_val, "refit": t_refit, "test": t_test,
            "total": t_val + (0.0 if np.isnan(t_refit) else t_refit) + t_test}


def solver_training(Xc: np.ndarray, y: np.ndarray, fit_idx: np.ndarray, tau: int, rho: float,
                    solver: str = "CLARABEL") -> tuple[float, np.ndarray]:
    """Adaptive Ridge training as a convex program (Eq. 7 with beta_t = V z_t):
    min (1/N)||y - sum_k x_k beta_k||^2 + rho((1/N) sum_t ||beta_t||^2 + ||V||_F^2). Returns (seconds, V)."""
    Z = error_information(Xc, y, tau)
    rows = fit_idx[~np.isnan(Z[fit_idx, 0])]
    zt = np.hstack([np.ones((len(rows), 1)), Z[rows]])
    x, yy = Xc[rows], y[rows]
    N, p = len(rows), Xc.shape[1]
    V = cp.Variable((p, zt.shape[1]))
    beta = zt @ V.T  # beta_t for every training row
    pred = cp.sum(cp.multiply(x, beta), axis=1)
    obj = cp.sum_squares(yy - pred) / N + rho * (cp.sum_squares(beta) / N + cp.sum_squares(V))
    prob = cp.Problem(cp.Minimize(obj))
    t0 = time.perf_counter()
    prob.solve(solver=solver)
    return time.perf_counter() - t0, V.value
