"""Adaptive Ridge: affine decision rule on past member errors (paper Section 3, Eq. 4-7)."""
import numpy as np


def lagged_errors(E: np.ndarray, tau: int, delay: int = 0) -> np.ndarray:
    """Stack the tau most recent *available* error rows for every time index.

    E is (T, p) with E[s] = X_s - y_s e. Row t of the result is
    [E[t-delay-tau], ..., E[t-delay-1]] flattened (tau * p); rows t < tau + delay
    (no full history, no zero padding) are NaN. `delay` withholds the most recent
    errors whose verifying observations are not yet available (Section 6.3).
    """
    T, p = E.shape
    out = np.full((T, tau * p), np.nan)
    for j in range(tau):
        lag = delay + tau - j  # block j holds error of time t - lag
        out[lag:, j * p:(j + 1) * p] = E[:T - lag]
    return out


def error_information(Xc: np.ndarray, y: np.ndarray, tau: int, delay: int = 0) -> np.ndarray:
    """Information set Z_t of Eq. (4) plus tau constant entries, shape (T, tau*(p+1)).

    Xc is (T, p) including the constant member in column 0; its error (1 - y) is part
    of Z_t as are the tau appended constant entries.
    """
    Z = lagged_errors(Xc - y[:, None], tau, delay)
    ones = np.where(np.isnan(Z[:, :1]), np.nan, 1.0) * np.ones((1, tau))
    return np.hstack([Z, ones])


def _transform(Z: np.ndarray, rows: np.ndarray, S_inv_half: np.ndarray | None):
    """Prepend the intercept entry of the affine rule and whiten by (S)^(-1/2)."""
    zp = np.hstack([np.ones((len(rows), 1)), Z[rows]])
    if S_inv_half is None:
        S = zp.T @ zp / len(rows) + np.eye(zp.shape[1])  # (1/N) sum_t z z' + I : penalty of Eq. (7)
        w, V = np.linalg.eigh(S)
        S_inv_half = (V / np.sqrt(w)) @ V.T
    return zp @ S_inv_half, S_inv_half


def _design(zt: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rows kron(z_t, x_t): theta = vec(V), V = [beta_0 | V_0] (p x (1+q)), index j*p + i."""
    return (zt[:, :, None] * x[:, None, :]).reshape(len(x), -1)


def _inv_shift(w: np.ndarray, lam: float) -> np.ndarray:
    """1/(w + lam) on the nonzero spectrum; zero eigen-directions are dropped (minimum-norm solution at lam = 0)."""
    d = np.maximum(w, 0.0) + lam
    tol = 1e-10 * max(float(np.max(w)), 1.0)
    return np.where(d > tol, 1.0 / np.where(d > tol, d, 1.0), 0.0)


def ridge_path(A: np.ndarray, y: np.ndarray, lambdas: list[float]) -> list[np.ndarray]:
    """Solve min (1/n)||y - A phi||^2 + lam ||phi||^2 for all lam from one factorization."""
    n, d = A.shape
    if n <= d:
        w, U = np.linalg.eigh(A @ A.T / n)
        Uy = U.T @ y
        return [A.T @ (U @ (_inv_shift(w, lam) * Uy)) / n for lam in lambdas]
    w, V = np.linalg.eigh(A.T @ A / n)
    Vb = V.T @ (A.T @ y) / n
    return [V @ (_inv_shift(w, lam) * Vb) for lam in lambdas]


def adaptive_ridge_predict(Xc: np.ndarray, y: np.ndarray, fit_idx: np.ndarray,
                           eval_idx: np.ndarray, tau: int, lambdas: list[float],
                           delay: int = 0) -> np.ndarray:
    """Fit on fit_idx, predict eval_idx for every regularization value.

    Minimizes (1/N)||y - X~beta||^2 + rho((1/N) sum_t ||beta_t||^2 + ||beta_0||^2 + ||V_0||_F^2)
    (Eq. 7) in closed form: beta_t = V z_t with V = [beta_0 | V_0]; the quadratic penalty is
    vec(V)'((Sigma_z + I) x I)vec(V), absorbed by whitening z. Training rows without a full
    history are dropped. Prediction at t is x_t' V z_t, with z_t built from errors of
    times < t - delay only. Returns (len(lambdas), len(eval_idx)).
    """
    Z = error_information(Xc, y, tau, delay)
    rows = fit_idx[~np.isnan(Z[fit_idx, 0])]
    assert len(rows) > 0, "fit segment too short for the error history"
    zt, S_inv_half = _transform(Z, rows, None)
    A = _design(zt, Xc[rows])
    sols = ridge_path(A, y[rows], lambdas)
    p, q1 = Xc.shape[1], zt.shape[1]
    zt_eval, _ = _transform(Z, eval_idx, S_inv_half)
    assert not np.isnan(zt_eval).any(), "evaluation rows lack error history"
    xe = Xc[eval_idx]
    out = np.empty((len(lambdas), len(eval_idx)))
    for i, phi in enumerate(sols):
        V = phi.reshape(q1, p).T  # (p, q1)
        out[i] = np.einsum("tp,pj,tj->t", xe, V, zt_eval)
    return out
