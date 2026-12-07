#!/usr/bin/env bash
# Runs the tests and every experiment (reduced solver sweep for exp6; add --full to exp6 for the paper grids).
set -e
python -m pytest -m "not market_data"
for n in 1 2 3 4 5 7 8 9; do python -m exp.exp$n; done
python -m exp.exp6
