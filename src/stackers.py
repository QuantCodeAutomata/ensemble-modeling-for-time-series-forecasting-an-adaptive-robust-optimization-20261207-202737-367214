"""Learned combiners with error-history features: direct-loss softmax gate and ADE-style arbitration.

Both use only member errors with timestamps strictly before t - delay (predict-then-update).
X is (T, 1 + m) with the constant member in column 0; only columns 1.. are combined.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src import config
from src.adaptive_ridge import lagged_errors


def _adam(grad_fn, params: list[np.ndarray], epochs: int, lr: float) -> None:
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    for step in range(1, epochs + 1):
        for i, g in enumerate(grad_fn()):
            m1[i] = 0.9 * m1[i] + 0.1 * g
            m2[i] = 0.999 * m2[i] + 0.001 * g * g
            params[i] -= lr * (m1[i] / (1 - 0.9 ** step)) / (np.sqrt(m2[i] / (1 - 0.999 ** step)) + 1e-8)


def _softmax(L: np.ndarray) -> np.ndarray:
    L = L - L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def gate_predict(X: np.ndarray, y: np.ndarray, fit_idx: np.ndarray, eval_idx: np.ndarray, tau: int,
                 reg: float, delay: int = 0) -> np.ndarray:
    """Direct-loss softmax gate: weights = softmax(Z_t W + b) over members, Z_t = last tau member
    errors; trained end-to-end on the squared error of the combined forecast with L2 penalty `reg`
    (full-batch Adam, manual gradients). The paper describes the gate only at a high level."""
    Xm = X[:, 1:]
    Z = lagged_errors(Xm - y[:, None], tau, delay)
    rows = fit_idx[~np.isnan(Z[fit_idx, 0])]
    Zf, Xf, yf = Z[rows], Xm[rows], y[rows]
    m = Xm.shape[1]
    W, b = np.zeros((Z.shape[1], m)), np.zeros(m)

    def grads():
        P = _softmax(Zf @ W + b)
        resid = (P * Xf).sum(1) - yf
        dL = (2.0 / len(yf)) * resid[:, None] * P * (Xf - (P * Xf).sum(1, keepdims=True))
        return [Zf.T @ dL + 2 * reg * W, dL.sum(0)]

    _adam(grads, [W, b], config.GATE_EPOCHS, config.GATE_LR)
    P = _softmax(Z[eval_idx] @ W + b)
    assert not np.isnan(P).any(), "evaluation rows lack error history"
    return (P * Xm[eval_idx]).sum(1)


def _fit_arbiters(Xm: np.ndarray, y: np.ndarray, fit_idx: np.ndarray, tau: int, delay: int):
    """One random-forest arbiter per member predicting its next absolute error from its own past
    signed errors (ADE-style arbitration, Cerqueira et al.)."""
    E = Xm - y[:, None]
    models = []
    for k in range(Xm.shape[1]):
        F = lagged_errors(E[:, [k]], tau, delay)
        rows = fit_idx[~np.isnan(F[fit_idx, 0])]
        rf = RandomForestRegressor(n_estimators=config.ADE_TREES, max_depth=config.ADE_MAX_DEPTH,
                                   min_samples_leaf=config.ADE_MIN_LEAF, random_state=0, n_jobs=1)
        models.append(rf.fit(F[rows], np.abs(E[rows, k])))
    return models


def _combine(Xm_eval, pred_err, win_err, win_corr, frac, agg, use_corr):
    """Committee = best `frac` of members by recent observed MAE; weights from predicted abs errors."""
    n, m = pred_err.shape
    keep = max(1, int(np.ceil(frac * m)))
    order = np.argsort(win_err, axis=1)
    mask = np.zeros((n, m), bool)
    np.put_along_axis(mask, order[:, :keep], True, axis=1)
    score = np.exp(-(pred_err - pred_err.min(1, keepdims=True))) if agg == "softmax" else 1.0 / (pred_err + 1e-6)
    if use_corr:
        score = score / np.maximum(win_corr, 1e-3)
    w = np.where(mask, score, 0.0)
    return (w / w.sum(1, keepdims=True) * Xm_eval).sum(1)


def _window_stats(E: np.ndarray, eval_idx: np.ndarray, W: int, delay: int):
    """Mean absolute error and mean (1 + correlation) with other members over the last W observed steps."""
    T, m = E.shape
    A = np.vstack([np.zeros((1, m)), np.cumsum(np.abs(E), 0)])
    S = np.vstack([np.zeros((1, m)), np.cumsum(E, 0)])
    P = np.zeros((T + 1, m, m))
    P[1:] = np.cumsum(E[:, :, None] * E[:, None, :], 0)
    hi = eval_idx - delay
    lo = np.maximum(hi - W, 0)
    n = (hi - lo).astype(float)[:, None]
    mae = (A[hi] - A[lo]) / n
    mu = (S[hi] - S[lo]) / n
    cov = (P[hi] - P[lo]) / n[:, :, None] - mu[:, :, None] * mu[:, None, :]
    sd = np.sqrt(np.maximum(np.einsum("tkk->tk", cov), 1e-12))
    corr = cov / (sd[:, :, None] * sd[:, None, :])
    return mae, 1.0 + (corr.sum(2) - 1.0) / max(m - 1, 1)


def ade_grid_predict(X: np.ndarray, y: np.ndarray, fit_idx: np.ndarray, eval_idx: np.ndarray, delay: int = 0,
                     only: tuple | None = None) -> tuple[list[tuple], list[np.ndarray]]:
    """ADE-style arbitration over the Table 7 grid (tau, committee window, retained fraction,
    aggregation, correlation reweighting). Returns (configs, predictions per config on eval_idx)."""
    Xm = X[:, 1:]
    E = Xm - y[:, None]
    cfgs = [(t, w, f, a, c) for t in config.ADE_TAU_GRID for w in config.ADE_COMMITTEE_WINDOW_GRID
            for f in config.ADE_FRACTION_GRID for a in config.ADE_AGGREGATIONS for c in config.ADE_CORRELATION]
    if only is not None:
        cfgs = [only]
    preds, cache = [], {}
    for tau, W, frac, agg, use_corr in cfgs:
        if tau not in cache:
            models = _fit_arbiters(Xm, y, fit_idx, tau, delay)
            cache[tau] = np.column_stack([
                mdl.predict(lagged_errors(E[:, [k]], tau, delay)[eval_idx]) for k, mdl in enumerate(models)])
        mae, corr = _window_stats(E, eval_idx, W, delay)
        preds.append(_combine(Xm[eval_idx], cache[tau], mae, corr, frac, agg, use_corr))
    return cfgs, preds
