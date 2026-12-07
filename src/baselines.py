"""Comparator methods of Section 5 / Table 7. X is (T, p) with the constant member in column 0.

Online functions return predictions for every t made from information before t only
(predict, then update). Batch functions fit on fit_idx and predict eval_idx.
"""
import numpy as np
from numba import njit
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

from src import config


def ridge_fit(X: np.ndarray, y: np.ndarray, reg: float, w: np.ndarray | None = None) -> np.ndarray:
    """min (1/n) sum w_i (y_i - x_i'b)^2 + reg ||b||^2 (weights normalised by sum w)."""
    if w is None:
        w = np.ones(len(y))
    sw = w.sum()
    H = (X * w[:, None]).T @ X / sw + reg * np.eye(X.shape[1])
    return np.linalg.solve(H, (X * w[:, None]).T @ y / sw)


def predict_mean(X: np.ndarray) -> np.ndarray:
    """Unweighted ensemble mean of the members (columns 1..)."""
    return X[:, 1:].mean(axis=1)


def predict_ridge(X: np.ndarray, y: np.ndarray, fit_idx: np.ndarray, eval_idx: np.ndarray,
                  reg: float) -> np.ndarray:
    """Static ridge fitted once on fit_idx."""
    return X[eval_idx] @ ridge_fit(X[fit_idx], y[fit_idx], reg)


def predict_discounted_ridge(X, y, fit_idx, eval_idx, gamma: float, reg: float) -> np.ndarray:
    """Ridge with observation weights gamma^age fitted once on fit_idx."""
    n = len(fit_idx)
    w = gamma ** np.arange(n - 1, -1, -1.0)
    return X[eval_idx] @ ridge_fit(X[fit_idx], y[fit_idx], reg, w)


def predict_rolling_ridge(X: np.ndarray, y: np.ndarray, eval_idx: np.ndarray, W: int,
                          reg: float) -> np.ndarray:
    """Ridge refitted at every step on the last W labelled observations (fewer if unavailable)."""
    T, p = X.shape
    outer = np.zeros((T + 1, p, p))
    outer[1:] = np.cumsum(X[:, :, None] * X[:, None, :], axis=0)
    xy = np.zeros((T + 1, p))
    xy[1:] = np.cumsum(X * y[:, None], axis=0)
    lo = np.maximum(eval_idx - W, 0)
    n = (eval_idx - lo).astype(float)
    H = (outer[eval_idx] - outer[lo]) / n[:, None, None] + reg * np.eye(p)
    b = np.linalg.solve(H, ((xy[eval_idx] - xy[lo]) / n[:, None])[:, :, None])[:, :, 0]
    return np.einsum("tp,tp->t", X[eval_idx], b)


@njit(cache=True)
def _ewa(Xm, y, W, eta_c, delay):
    T, m = Xm.shape
    cum = np.zeros((T + 1, m))
    for t in range(T):
        for k in range(m):
            cum[t + 1, k] = cum[t, k] + (Xm[t, k] - y[t]) ** 2
    out = np.empty(T)
    for t in range(T):
        tv = max(t - delay, 0)  # outcomes of rows >= t - delay are not yet verified
        lo = 0 if W <= 0 else max(0, tv - W)
        nw = max(tv - lo, 1)
        eta = np.sqrt(eta_c / nw)
        reg = cum[tv] - cum[lo]
        mn = reg.min()
        w = np.exp(-eta * (reg - mn))
        out[t] = np.dot(w / w.sum(), Xm[t])
    return out


def predict_windowed_ewa(X: np.ndarray, y: np.ndarray, W: int, delay: int = 0) -> np.ndarray:
    """Exponential weights from squared member losses over the last W verified steps (0 = full history);
    eta = sqrt(8 ln m / window length). `delay` rows of most recent outcomes are withheld."""
    Xm = np.ascontiguousarray(X[:, 1:])
    return _ewa(Xm, y, W, 8.0 * np.log(Xm.shape[1]), delay)


@njit(cache=True)
def _hedge(Xm, y, eta, anytime_c):
    T, m = Xm.shape
    w = np.ones(m) / m
    out = np.empty(T)
    for t in range(T):
        out[t] = np.dot(w, Xm[t])
        e = np.sqrt(anytime_c / (t + 1)) if eta <= 0 else eta
        w = w * np.exp(-e * (Xm[t] - y[t]) ** 2)
        s = w.sum()
        if s == 0 or not np.isfinite(s):
            w = np.ones(m) / m
        else:
            w = w / s
    return out


def predict_hedge(X: np.ndarray, y: np.ndarray, eta: float) -> np.ndarray:
    """Hedge on cumulative squared losses; eta <= 0 selects the anytime rate sqrt(8 ln m / t)."""
    Xm = np.ascontiguousarray(X[:, 1:])
    return _hedge(Xm, y, eta, 8.0 * np.log(Xm.shape[1]))


@njit(cache=True)
def _fixed_share(Xm, y, eta, alpha):
    T, m = Xm.shape
    w = np.ones(m) / m
    out = np.empty(T)
    for t in range(T):
        out[t] = np.dot(w, Xm[t])
        loss = (Xm[t] - y[t]) ** 2
        w = w * np.exp(-eta * (loss - loss.min()))
        w = w / w.sum()
        w = (1 - alpha) * w + alpha / (m - 1) * (1 - w)
    return out


def predict_fixed_share(X: np.ndarray, y: np.ndarray, eta: float, alpha: float) -> np.ndarray:
    """Fixed Share: exponential update, then a share alpha of mass is spread over the others."""
    return _fixed_share(np.ascontiguousarray(X[:, 1:]), y, eta, alpha)


@njit(cache=True)
def _pa(X, y, eps, C, delay):
    T, p = X.shape
    w = np.zeros(p)
    w[1:] = 1.0 / (p - 1)
    out = np.empty(T)
    for t in range(T):
        s = t - delay - 1  # newest verified outcome
        if s >= 0:
            ps = np.dot(w, X[s])
            loss = max(abs(ps - y[s]) - eps, 0.0)
            step = min(C, loss / max(np.dot(X[s], X[s]), 1e-12))
            w = w + np.sign(y[s] - ps) * step * X[s]
        out[t] = np.dot(w, X[t])
    return out


def predict_pa(X: np.ndarray, y: np.ndarray, eps: float, C: float, delay: int = 0) -> np.ndarray:
    """Passive-Aggressive-I regression (epsilon-insensitive loss, step capped by C), with intercept.
    `delay` rows of most recent outcomes are withheld from the updates."""
    return _pa(np.ascontiguousarray(X), y, eps, C, delay)


@njit(cache=True)
def _rls(X, y, lam, delta):
    T, p = X.shape
    w = np.zeros(p)
    w[1:] = 1.0 / (p - 1)
    P = delta * np.eye(p)
    out = np.empty(T)
    for t in range(T):
        x = X[t]
        out[t] = np.dot(w, x)
        Px = P @ x
        K = Px / (lam + np.dot(x, Px))
        w = w + K * (y[t] - out[t])
        P = (P - np.outer(K, Px)) / lam
        P = 0.5 * (P + P.T)
    return out


def predict_rls(X: np.ndarray, y: np.ndarray, forget: float, delta: float = 1000.0) -> np.ndarray:
    """Recursive least squares with forgetting factor and intercept."""
    return _rls(np.ascontiguousarray(X), y, forget, delta)


def predict_tree(X, y, fit_idx, eval_idx, depth: int) -> np.ndarray:
    """Regression-tree stacker: member forecasts -> target, fitted once (no error feedback)."""
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=config.STACKER_MIN_LEAF, random_state=0)
    tree.fit(X[fit_idx, 1:], y[fit_idx])
    return tree.predict(X[eval_idx, 1:])


def predict_gbrt(X, y, fit_idx, eval_idx, depth: int, lr: float) -> np.ndarray:
    """Gradient-boosted regression-tree stacker (50 trees), fitted once."""
    model = GradientBoostingRegressor(n_estimators=config.GBRT_TREES, learning_rate=lr, max_depth=depth,
                                      min_samples_leaf=config.STACKER_MIN_LEAF, random_state=0)
    model.fit(X[fit_idx, 1:], y[fit_idx])
    return model.predict(X[eval_idx, 1:])
