"""24-hour tropical-cyclone intensity forecasting, two basins (Section 6.3, Table 3). Run: python -m exp.exp9."""
import pandas as pd

from data.data_loader import load_hurricane
from src import config
from src.real_study import improvement, run_core_methods, split_counts

BASIN_NAMES = {"NA": "North Atlantic", "EP": "Eastern Pacific"}


def run_basin(basin: str, delay: int) -> tuple[pd.DataFrame, dict]:
    """Core methods plus FSSE/OFCL benchmarks on one basin; Adaptive Ridge errors are delayed by `delay` rows."""
    df = load_hurricane(basin)
    X = df[config.HURRICANE_PAPER_MEMBERS].to_numpy(float)
    y = df["TRUTH"].to_numpy(float)
    counts = split_counts(len(y), config.HURRICANE_SPLIT)
    print(f"{basin}: n={len(y)} split={counts} delay={delay}")
    bench = {k: df[k].to_numpy(float) for k in config.HURRICANE_BENCHMARKS}
    return run_core_methods(X, y, counts, delay=delay, benchmarks=bench)


def main() -> None:
    tables = []
    for delay in config.HURRICANE_DELAY_ROWS:
        for basin in ("NA", "EP"):
            table, cfgs = run_basin(basin, delay)
            print(table.round(2).to_string()); print(cfgs)
            tables.append(table.round(2).assign(basin=BASIN_NAMES[basin], delay_rows=delay).reset_index(names="method"))
            imp = improvement(table, "Adaptive Ridge", "Ridge")["MAE"]
            print(f"{basin} delay={delay}: Adaptive Ridge MAE gain over ridge {imp:.1f}%")
    pd.concat(tables).to_csv("results/exp9_table3.csv", index=False)


if __name__ == "__main__":
    main()
