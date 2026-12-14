#!/usr/bin/env bash
# Runs every experiment reported in the paper and writes the five report outputs to results/.
# Each run overwrites the previous files.
# The original preset is still available for reproducibility:  python3 evaluate.py --preset original
set -e
cd "$(dirname "$0")"
Q100=queries/evaluation_queries_100.csv
python3 evaluate.py                                                        # proposed settings, 56 curated queries
python3 evaluate.py --queries $Q100 --expected-count 100 --no-examples --out-prefix results/new100_proposed   # 100 generated queries
python3 sweep.py                                                           # sensitivity analysis, 56 queries
python3 sweep.py --queries $Q100 --out-prefix results/sweep_new100         # sensitivity analysis, 100 queries
