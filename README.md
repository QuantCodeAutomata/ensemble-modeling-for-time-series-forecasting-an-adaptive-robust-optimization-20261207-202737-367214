# Adaptive Ridge ensembles for time-series forecasting

Replication of **"Ensemble Modeling for Time Series Forecasting: an Adaptive Robust Optimization Approach"**
by Léonard Boussioux, Henry Mao and Dimitris Bertsimas.
Authors' code: https://github.com/leobix/adaptive_ensemble

The paper combines the forecasts of `m` ensemble members with an affine adaptive decision rule
`beta_t = beta_0 + V_0 Z_t`, where `Z_t` stacks the last `tau` member forecast errors (Adaptive Ridge, obtained from
an adaptive robust optimization formulation). This repository implements the closed-form regularized
least-squares version of the rule, the comparator methods, and the paper's synthetic and real-world studies.

## Experiments

| Command | Paper content |
|---|---|
| `python -m exp.exp1` | Sensitivity under gradual drift: ensemble size, drift scale, window `tau`, pre-test history (Figure 2) |
| `python -m exp.exp2` | 15 deployable methods in eight disturbance scenarios, paired Wilcoxon tests with Holm correction (Figure 3, Tables 8-9) |
| `python -m exp.exp3` | Grid sensitivity of Adaptive Ridge, `tau` x regularization (Table 10) |
| `python -m exp.exp4` | Limited-history boundary analysis (Table 11) |
| `python -m exp.exp5` | Correlated members, `r` from 0 to 0.99 (Table 12) |
| `python -m exp.exp6 [--full]` | Computational cost: per-phase runtimes, history scaling, solver-based training time (Tables 13-15); `--full` uses the paper grids (`N` up to 3,000, `tau` up to 25, 30 seeds) |
| `python -m exp.exp7` | Wind-speed forecasting, Safi, Morocco (Table 1) |
| `python -m exp.exp8` | Appliance energy forecasting (Table 2) |
| `python -m exp.exp9` | 24-hour tropical-cyclone intensity, North Atlantic and Eastern Pacific (Table 3) |

All outputs are written to `results/`; the comparison with the paper's numbers, the deviations and the items not
reproduced are in `results/RESULTS.md`.

## Layout

- `src/` library modules: `adaptive_ridge.py` (closed-form Adaptive Ridge), `baselines.py`, `stackers.py`,
  `protocol.py` (train / validation / test protocol), `metrics.py`, `synthetic_study.py`, `real_study.py`, `timing.py`,
  `config.py` (all parameters).
- `data/generate_synthetic.py` synthetic generator for the eight disturbance scenarios;
  `data/data_loader.py` downloads the authors' published forecast series (cached under `/tmp`).
- `exp/` experiment scripts, `tests/` pytest suite, `results/` aggregate tables and static plots.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"
./reproduce.sh
```

The real-world studies download the member forecasts and targets published by the authors; they need network access
only. No market-data API key is required.
