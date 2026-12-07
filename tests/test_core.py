"""Unit tests on small synthetic inputs for the shared components."""
import numpy as np
import pytest

from data.generate_synthetic import generate_scenario
from src import config
from src.adaptive_ridge import adaptive_ridge_predict, error_information, lagged_errors
from src.metrics import compute_metrics, cvar
from src.protocol import evaluate_methods, scale_for_split, split_indices


def test_cvar_matches_mean_of_worst_fraction():
    e = np.arange(1.0, 101.0)
    assert cvar(e, 0.05) == pytest.approx(np.mean(e[-5:]))
    assert cvar(e, 0.15) == pytest.approx(np.mean(e[-15:]))


def test_cvar_matches_rockafellar_uryasev_minimum():
    rng = np.random.default_rng(0)
    e = np.abs(rng.normal(size=200))
    zetas = np.linspace(0, e.max(), 4001)
    ru = min(z + np.maximum(e - z, 0).sum() / (0.15 * len(e)) for z in zetas)
    assert cvar(e, 0.15) <= ru + 1e-9
    assert cvar(e, 0.15) == pytest.approx(ru, rel=1e-2)


def test_metrics_perfect_forecast_is_zero_and_ordering():
    y = np.linspace(1, 2, 50)
    m = compute_metrics(y, y)
    assert all(v == 0 for v in m.values())
    m = compute_metrics(y + 0.1, y)
    assert m["MAE"] == pytest.approx(0.1) and m["RMSE"] == pytest.approx(0.1)
    assert m["CVAR_05"] >= m["CVAR_15"] >= m["MAE"] - 1e-12


def test_lagged_errors_use_only_strictly_past_rows_without_padding():
    E = np.arange(10.0)[:, None]
    Z = lagged_errors(E, tau=3)
    assert np.isnan(Z[:3, 0]).all() and not np.isnan(Z[3:]).any()
    assert list(Z[5]) == [2.0, 3.0, 4.0]  # errors of t-3..t-1
    Zd = lagged_errors(E, tau=3, delay=2)
    assert not np.isnan(Zd[5:]).any() and np.isnan(Zd[:5, 0]).all()
    assert list(Zd[7]) == [2.0, 3.0, 4.0]  # outcome of t-1, t-2 withheld


def test_error_information_dimension_and_constants():
    rng = np.random.default_rng(1)
    X = np.hstack([np.ones((30, 1)), rng.normal(size=(30, 4))])
    y = rng.normal(size=30)
    Z = error_information(X, y, tau=2)
    assert Z.shape == (30, 2 * 5 + 2)
    assert np.all(Z[2:, -2:] == 1.0)


def test_adaptive_ridge_prediction_is_causal():
    rng = np.random.default_rng(2)
    T = 300
    y = np.sin(np.arange(T) / 10)
    X = np.hstack([np.ones((T, 1)), y[:, None] + rng.normal(0, .3, (T, 3))])
    fit, ev = np.arange(200), np.arange(200, 300)
    p1 = adaptive_ridge_predict(X, y, fit, ev, 3, [1e-2])[0]
    y2 = y.copy()
    y2[250:] += 5.0  # change of later targets must not change earlier predictions
    p2 = adaptive_ridge_predict(X, y2, fit, ev, 3, [1e-2])[0]
    assert np.allclose(p1[:51], p2[:51])
    assert not np.allclose(p1[51:], p2[51:])


def test_adaptive_ridge_recovers_error_feedback_on_ar_errors():
    # member error follows e_t = 0.9 e_{t-1} + noise: error feedback should beat a static combination
    rng = np.random.default_rng(3)
    T = 2000
    y = rng.normal(size=T)
    e = np.zeros(T)
    for t in range(1, T):
        e[t] = 0.9 * e[t - 1] + 0.1 * rng.normal()
    X = np.hstack([np.ones((T, 1)), (y + e)[:, None]])
    fit, ev = np.arange(1500), np.arange(1500, T)
    p = adaptive_ridge_predict(X, y, fit, ev, 2, [1e-4])[0]
    static = X[ev, 1]
    assert np.sqrt(np.mean((p - y[ev]) ** 2)) < 0.5 * np.sqrt(np.mean((static - y[ev]) ** 2))


@pytest.mark.parametrize("scenario", config.SCENARIOS)
def test_generator_shapes_and_determinism(scenario):
    X, y = generate_scenario(scenario, m=5, seed=3)
    X2, y2 = generate_scenario(scenario, m=5, seed=3)
    assert X.shape == (config.SERIES_LENGTH, 5) and y.shape == (config.SERIES_LENGTH,)
    assert np.array_equal(X, X2) and np.array_equal(y, y2)
    assert np.isfinite(X).all()


def test_sudden_shift_only_inside_test_segment():
    Xn, _ = generate_scenario("none", m=5, seed=4)
    Xs, _ = generate_scenario("sudden", m=5, seed=4)
    d = np.abs(Xs - Xn).max(axis=1)
    k = int(0.85 * config.SERIES_LENGTH) - 1  # t is 1-based: shift starts at t = 3400
    assert d[:k].max() < 1e-9
    assert d[k:].min() > 0


def test_gradual_drift_grows_with_time():
    Xn, _ = generate_scenario("none", m=10, seed=5)
    Xg, _ = generate_scenario("gradual", m=10, seed=5)
    d = np.abs(Xg - Xn)
    assert d[:500].mean() < d[-500:].mean()


def test_split_and_scaling_use_only_fit_segment():
    tr, va, te = split_indices(300, 100)
    assert len(tr) == 200 and len(va) == 100 and len(te) == 100
    assert tr[-1] < va[0] and va[-1] < te[0]
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(400, 3)), rng.normal(size=400)
    Xs, ys, mu, sg = scale_for_split(X, y, tr)
    assert mu == pytest.approx(y[tr].mean()) and ys[tr].std(ddof=1) == pytest.approx(1.0)
    assert np.all(Xs[:, 0] == 1.0)


def test_protocol_runs_all_core_methods_and_oracle_is_best_member():
    X, y = generate_scenario("gradual", m=4, seed=1)
    X, y = X[-700:], y[-700:]
    methods = ["adaptive_ridge", "mean", "ridge", "ridge_rolling", "rls", "pa", "ewa_window",
               "best_member_hindsight"]
    res = evaluate_methods(X, y, 300, 150, 250, methods, tau_grid=[2], lambda_grid=[1e-2, 1e-1])
    assert set(res) == set(methods)
    for r in res.values():
        assert np.isfinite(r["metrics"]["RMSE"]) and len(r["pred"]) == 250
    best = min(np.sqrt(np.mean((X[-250:, k] - y[-250:]) ** 2)) for k in range(4))
    assert res["best_member_hindsight"]["metrics"]["RMSE"] == pytest.approx(best)
