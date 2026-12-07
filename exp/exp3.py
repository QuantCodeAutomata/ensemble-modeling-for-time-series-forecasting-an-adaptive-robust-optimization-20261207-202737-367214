"""Diagnostic grid of Adaptive Ridge window tau x regularization under gradual drift (Table 10).
Run: python -m exp.exp3 [--seeds N]."""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config
from src.synthetic_study import adaptive_ridge_surface, make_realization


def one_seed(seed: int) -> dict:
    X, y = make_realization("gradual", seed)
    return adaptive_ridge_surface(X, y, config.N_TRAIN, config.N_VAL, config.N_TEST,
                                  config.EXP3_TAU_GRID, config.AR_LAMBDA_GRID)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=config.N_SEEDS)
    args = ap.parse_args()
    res = Parallel(n_jobs=4)(delayed(one_seed)(s) for s in range(1, args.seeds + 1))
    taus, lams = config.EXP3_TAU_GRID, config.AR_LAMBDA_GRID
    mean_test = np.mean([r["test_rmse"] for r in res], axis=0)
    sel_tau = np.bincount([r["selected"][0] for r in res], minlength=len(taus))
    sel_lam = np.bincount([r["selected"][1] for r in res], minlength=len(lams))
    sel_rmse = np.array([r["test_rmse"][r["selected"]] for r in res])
    table = pd.DataFrame(mean_test, index=[f"tau={t}" for t in taus], columns=[f"lambda={l:g}" for l in lams])
    table["selected_seeds"] = sel_tau
    table.loc["selected_seeds"] = list(sel_lam) + [np.nan]
    table.to_csv("results/exp3_grid.csv")
    pd.DataFrame({"mean_test_rmse": [sel_rmse.mean()], "std_test_rmse": [sel_rmse.std(ddof=1)],
                  "n_seeds": [len(res)]}).to_csv("results/exp3_selected.csv", index=False)
    print(table.round(4).to_string())
    print(f"validation-selected test RMSE {sel_rmse.mean():.4f} +- {sel_rmse.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
