#!/usr/bin/env bash
# Runs the tests and every experiment (exp6 with the paper solver grids; this takes a long time).
set -e
python -m pytest -m "not market_data"
for n in 1 2 3 4 5 7 8 9; do python -m exp.exp$n; done
python -m exp.exp6 --full
