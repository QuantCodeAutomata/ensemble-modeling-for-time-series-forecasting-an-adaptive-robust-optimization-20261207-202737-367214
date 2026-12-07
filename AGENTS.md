# Guide for coding agents

Implements "Ensemble Modeling for Time Series Forecasting: an Adaptive Robust Optimization Approach"
(Boussioux, Mao, Bertsimas): Adaptive Ridge and comparators, synthetic studies (exp1-exp6) and three real-world
case studies (exp7-exp9).

## Layout
- `src/` flat library modules; `src/config.py` holds every parameter as a module-level variable with a source comment
  (paper values and run values are adjacent `*_PAPER` / `*_RUN` variables where they differ).
- `data/generate_synthetic.py` generates the synthetic scenarios; `data/data_loader.py` loads the real-world series
  (authors' published files, cached in `/tmp/adaptive_ensemble_cache`).
- `exp/expN.py` experiments, run from the repository root as `python -m exp.expN`.
- `tests/` pytest tests; `results/` aggregate CSV tables and PNG plots plus `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"`
- Experiments: `python -m exp.exp1` ... `python -m exp.exp5`, `python -m exp.exp7`, `python -m exp.exp8`,
  `python -m exp.exp9`; exp6 with the full paper configuration: `python -m exp.exp6 --full`
  (omit `--full` for the reduced solver sweep). `./reproduce.sh` runs everything.

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; no time series or `.html` files in the repository.
- Experiment commands overwrite the files in `results/`. After a rerun, check the numbers and verdicts in
  `results/RESULTS.md` against the new files and update them by hand.
- API keys, if ever needed, live in an uncommitted `.env`.
