"""Synthetic sensitivity study under gradual drift (Figure 2, Appendix B.2): varying ensemble size,
drift scale, window size tau and pre-test history length. Run: python -m exp.exp1 [--seeds N]."""
import argparse
import time

import pandas as pd

from exp.plotting import panel_plot
from src import config
from src.synthetic_study import run_grid, summarize

PANELS = {"a": "number of members m", "b": "drift scale", "c": "window tau", "d": "observations before testing"}


def build_jobs(seeds: list[int]) -> list[dict]:
    """One job per (panel, x, seed); all other dimensions stay at their defaults."""
    jobs = []
    for s in seeds:
        base = dict(scenario="gradual", seed=s, methods=config.EXP1_METHODS)
        jobs += [{**base, "m": m, "label": {"panel": "a", "x": m}} for m in config.EXP1_MEMBERS]
        jobs += [{**base, "drift": d, "label": {"panel": "b", "x": d}} for d in config.EXP1_DRIFT]
        jobs += [{**base, "tau_grid": [t], "label": {"panel": "c", "x": t}} for t in config.EXP1_TAU]
        jobs += [{**base, "n_pre": h, "label": {"panel": "d", "x": h}} for h in config.EXP1_HISTORY]
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=config.N_SEEDS)
    args = ap.parse_args()
    t0 = time.time()
    df = run_grid(build_jobs(list(range(1, args.seeds + 1))))
    summary = summarize(df, ["panel", "x"])
    summary.to_csv("results/exp1_summary.csv", index=False)
    panel_plot(summary, PANELS, "results/exp1_rmse_panels.png")
    table = summary.pivot_table(index=["panel", "x"], columns="method", values="RMSE_mean", sort=False)
    print(table.round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
