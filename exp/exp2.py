"""Synthetic comparison of 15 deployable ensemble methods across eight disturbance scenarios
(Figure 3, Tables 8-9). Run: python -m exp.exp2 [--seeds N]."""
import argparse
import time

from src import config
from src.synthetic_study import paired_tests, run_grid, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=config.N_SEEDS)
    args = ap.parse_args()
    t0 = time.time()
    methods = config.EXP2_METHODS + [config.EXP2_ORACLE]
    jobs = [{"scenario": sc, "seed": s, "methods": methods, "label": {"scenario": sc}}
            for s in range(1, args.seeds + 1) for sc in config.SCENARIOS]
    df = run_grid(jobs)
    summary = summarize(df, ["scenario"])
    summary.to_csv("results/exp2_summary.csv", index=False)
    tests = paired_tests(df, ["scenario"])
    ranks = (summary[summary.method.isin(config.EXP2_METHODS)]
             .assign(rank=lambda d: d.groupby("scenario")["RMSE_mean"].rank(method="min"))
             .query("method == 'adaptive_ridge'")[["scenario", "rank"]])
    tests = tests.merge(ranks, on="scenario").set_index("scenario").loc[config.SCENARIOS].reset_index()
    tests.to_csv("results/exp2_paired_tests.csv", index=False)
    table = summary.pivot_table(index="method", columns="scenario", values="RMSE_mean")[config.SCENARIOS]
    print(table.round(4).to_string())
    print(tests.round(5).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
