"""Safi (Morocco) next-hour wind-speed forecasting (Section 6.1, Table 1). Run: python -m exp.exp7."""
import numpy as np

from data.data_loader import load_safi
from src import config
from src.real_study import improvement, run_core_methods, split_counts


def main() -> None:
    X, y, cols = load_safi()
    counts = split_counts(len(y), config.SAFI_SPLIT)
    print(f"Safi: n={len(y)} members={cols} split={counts}")
    table, cfgs = run_core_methods(X, y, counts)
    table.round(3).to_csv("results/exp7_table1.csv")
    imp = improvement(table, "Adaptive Ridge", "Best model in hindsight").round(1)
    imp_ridge = improvement(table, "Adaptive Ridge", "Ridge").round(1)
    imp.to_frame("pct_reduction_vs_hindsight").assign(pct_reduction_vs_ridge=imp_ridge).to_csv("results/exp7_improvement.csv")
    print(table.round(3).to_string())
    print(cfgs)
    print(imp.to_dict())


if __name__ == "__main__":
    main()
