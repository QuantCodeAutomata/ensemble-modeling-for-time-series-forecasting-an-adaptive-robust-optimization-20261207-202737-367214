"""Appliance energy forecasting, UCI dataset (Section 6.2, Table 2). Run: python -m exp.exp8."""
from data.data_loader import load_energy
from src import config
from src.real_study import improvement, run_core_methods


def main() -> None:
    X, y, cols = load_energy()
    n_tot = sum(config.ENERGY_COUNTS)
    X, y = X[-n_tot:], y[-n_tot:]
    print(f"Energy: n={len(y)} members={cols} split={config.ENERGY_COUNTS}")
    table, cfgs = run_core_methods(X, y, config.ENERGY_COUNTS)
    table.round(2).to_csv("results/exp8_table2.csv")
    imp = improvement(table, "Adaptive Ridge", "Best model in hindsight").round(1)
    imp.to_frame("pct_reduction_vs_hindsight").assign(
        pct_reduction_vs_ridge=improvement(table, "Adaptive Ridge", "Ridge").round(1)).to_csv("results/exp8_improvement.csv")
    print(table.round(2).to_string())
    print(cfgs)
    print(imp.to_dict())


if __name__ == "__main__":
    main()
