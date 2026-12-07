"""Correlated ensemble members: base-error correlation r from 0 to 0.99 (Table 12).
Run: python -m exp.exp5 [--seeds N]."""
import argparse

from src import config
from src.synthetic_study import paired_tests, run_grid, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=config.N_SEEDS)
    args = ap.parse_args()
    jobs = [{"scenario": "gradual", "seed": s, "corr": r, "methods": config.EXP5_METHODS, "label": {"r": r}}
            for s in range(1, args.seeds + 1) for r in config.EXP5_CORRELATIONS]
    df = run_grid(jobs)
    summary = summarize(df, ["r"])
    summary.to_csv("results/exp5_summary.csv", index=False)
    tests = paired_tests(df, ["r"])
    tests.to_csv("results/exp5_paired_tests.csv", index=False)
    print(summary.pivot_table(index="r", columns="method", values="RMSE_mean")[config.EXP5_METHODS].round(4).to_string())
    print(tests.round(5).to_string())


if __name__ == "__main__":
    main()
