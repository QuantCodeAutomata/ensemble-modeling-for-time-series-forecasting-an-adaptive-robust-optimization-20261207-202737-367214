"""Synthetic ensemble-forecast generator (paper Appendix B.1, Section 5)."""
import numpy as np

from src import config


def generate_target(T: int, rng: np.random.Generator) -> np.ndarray:
    """y(t) = sin(2 pi t / 500) + eps(t), eps ~ N(0, 0.1), t = 1..T."""
    t = np.arange(1, T + 1)
    return np.sin(2 * np.pi * t / config.TARGET_PERIOD) + rng.normal(0.0, config.TARGET_NOISE_STD, T)


def _base_errors(T: int, m: int, biases: np.ndarray, stds: np.ndarray, corr: float,
                 rng: np.random.Generator) -> np.ndarray:
    """eps(t) ~ N(b, D C D) with C_kk = 1, C_kj = corr, via one shared shock (T x m)."""
    idio = rng.standard_normal((T, m))
    if corr == 0.0:
        z = idio
    else:
        common = rng.standard_normal((T, 1))
        z = np.sqrt(corr) * common + np.sqrt(1.0 - corr) * idio
    return biases + stds * z


def generate_scenario(scenario: str, T: int = config.SERIES_LENGTH, m: int = config.N_MEMBERS,
                      seed: int = 1, corr: float = 0.0,
                      sigma_drift: float = config.DRIFT_BIAS_STD,
                      s_drift: float = config.DRIFT_STD_RANGE) -> tuple[np.ndarray, np.ndarray]:
    """Return member forecasts X (T x m) and target y (T,) for one seeded realization.

    scenario in {none, gradual, sudden, periodic, persistent, degradation,
    degradation_best, correlated}; `corr` sets the base-error correlation (the
    'correlated' scenario uses config.CORRELATED_R when corr is 0) and the
    gradual-drift disturbance is applied on top for 'gradual' and 'correlated'.
    """
    rng_y = np.random.default_rng(config.SEED_Y_OFFSET + seed)
    rng = np.random.default_rng(seed)
    y = generate_target(T, rng_y)
    t = np.arange(1, T + 1)[:, None]
    biases = rng.uniform(-config.BIAS_RANGE, config.BIAS_RANGE, m)
    stds = rng.uniform(0.0, config.STD_RANGE, m)
    if scenario == "correlated" and corr == 0.0:
        corr = config.CORRELATED_R
    X = y[:, None] + _base_errors(T, m, biases, stds, corr, rng)

    if scenario == "none":
        pass
    elif scenario in ("gradual", "correlated"):
        drift_bias = rng.normal(0.0, sigma_drift, m)
        drift_std = rng.uniform(0.0, s_drift, m)
        X = X + (t / T) * (drift_bias + drift_std * rng.standard_normal((T, m)))
    elif scenario == "sudden":
        jumps = rng.normal(0.0, config.SHIFT_STD, m)
        X = X + jumps * (t >= int(np.floor(config.SHIFT_FRACTION * T)))
    elif scenario == "periodic":
        amp = rng.uniform(0.0, config.PERIODIC_AMPLITUDE, m)
        phase = rng.uniform(0.0, 2 * np.pi, m)
        X = X + amp * np.sin(2 * np.pi * t / config.PERIODIC_PERIOD + phase)
    elif scenario == "persistent":
        c = rng.uniform(-config.PERSISTENT_RANGE, config.PERSISTENT_RANGE, m)
        X = X + c * t / T
    elif scenario in ("degradation", "degradation_best"):
        if scenario == "degradation":
            n_deg = max(1, int(round(config.DEGRADED_FRACTION * m)))
            degraded = rng.permutation(m)[:n_deg]
        else:
            degraded = np.array([int(np.argmin(np.abs(biases) + stds))])
        for k in degraded:
            a = rng.uniform(*config.DEGRADATION_RANGE)
            X[:, k] += (t[:, 0] / T) * a * rng.standard_normal(T)
    else:
        raise ValueError(f"unknown scenario {scenario}")
    return X, y
