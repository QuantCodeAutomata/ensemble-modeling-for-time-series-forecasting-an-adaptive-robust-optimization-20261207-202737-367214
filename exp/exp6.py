"""Computational cost analysis (Appendix D, Tables 13-15): per-phase runtimes, history scaling and
solver-based training time. Run: python -m exp.exp6 [--full]."""
import argparse
import resource

import numpy as np
import pandas as pd

from data.generate_synthetic import generate_scenario
from src import config
from src.protocol import scale_for_split
from src.timing import median_time, solver_training, time_method

METHODS = ["adaptive_ridge", "pa", "rls", "ridge_rolling", "ewa_window", "hedge", "fixed_share", "gate", "gbrt", "ade"]


def series(n_pre: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    X, y = generate_scenario("gradual", T=n_pre + config.N_TEST, seed=seed)
    return X, y


def phase_table() -> pd.DataFrame:
    """Table 13: median seconds per phase under the default split."""
    X, y = series(config.N_TRAIN + config.N_VAL)
    rows = []
    for name in METHODS:
        r = time_method(name, X, y, config.N_TRAIN, config.N_VAL, config.N_TEST)
        rows.append({"method": name, **{k: round(v, 5) for k, v in r.items()}})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def history_scaling() -> pd.DataFrame:
    """Complete Adaptive Ridge pipeline (grid, refit, test pass) at 3,000 and 100,000 pre-test observations."""
    rows = []
    for n_pre in (config.N_TRAIN + config.N_VAL, config.EXP6_HISTORY_LARGE):
        X, y = series(n_pre)
        n_train = int(round(config.TRAIN_VAL_RATIO * n_pre))
        r = time_method("adaptive_ridge", X, y, n_train, n_pre - n_train, config.N_TEST)
        rows.append({"history": n_pre, **{k: round(v, 5) for k, v in r.items()}})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def solver_scaling(n_grid: list[int], tau_grid: list[int], seeds: int) -> pd.DataFrame:
    """Tables 14-15: mean convex-program training time vs N (tau = 5) and vs tau (N = 3,000)."""
    rows = []
    settings = [("N", n, 5) for n in n_grid] + [("tau", 3000, t) for t in tau_grid if t != 5 or 3000 not in n_grid]
    for kind, n, tau in settings:
        times = []
        for seed in range(1, seeds + 1):
            X, y = series(n + config.N_VAL, seed)
            fit = np.arange(n)
            Xc, yc, _, _ = scale_for_split(X, y, fit)
            times.append(solver_training(Xc, yc, fit, tau, config.EXP6_SOLVER_RHO)[0])
        rows.append({"sweep": kind, "N": n, "tau": tau, "mean_seconds": round(float(np.mean(times)), 3), "seeds": seeds})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="paper solver grids and 30 seeds")
    full = parser.parse_args().full
    phase_table().to_csv("results/exp6_phases.csv", index=False)
    history_scaling().to_csv("results/exp6_history_scaling.csv", index=False)
    n_grid, tau_grid, seeds = ((config.EXP6_SOLVER_N_PAPER, config.EXP6_SOLVER_TAU_PAPER,
                                config.EXP6_SOLVER_SEEDS_PAPER) if full else
                               (config.EXP6_SOLVER_N_RUN, config.EXP6_SOLVER_TAU_RUN, config.EXP6_SOLVER_SEEDS_RUN))
    solver_scaling(n_grid, tau_grid, seeds).to_csv("results/exp6_solver_scaling.csv", index=False)
    print("peak RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


if __name__ == "__main__":
    main()
