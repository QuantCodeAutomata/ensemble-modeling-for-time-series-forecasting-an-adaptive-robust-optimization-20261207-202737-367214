"""Limited-history boundary analysis under gradual drift (Table 11). Run: python -m exp.exp4 [--seeds N]."""
import argparse

from src import config
from src.synthetic_study import run_grid, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=config.N_SEEDS)
    args = ap.parse_args()
    jobs = [{"scenario": "gradual", "seed": s, "n_pre": h, "methods": config.EXP4_METHODS, "label": {"history": h}}
            for s in range(1, args.seeds + 1) for h in config.EXP4_HISTORY]
    df = run_grid(jobs)
    summary = summarize(df, ["history"])
    summary.to_csv("results/exp4_summary.csv", index=False)
    print(summary.pivot_table(index="history", columns="method", values="RMSE_mean")[config.EXP4_METHODS].round(4).to_string())


if __name__ == "__main__":
    main()
