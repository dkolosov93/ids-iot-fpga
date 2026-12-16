#!/usr/bin/env bash
# Step 6: tables and figures -> results/report, results/figs.
# Run from the repository root. GPUS="0 1" uses those GPUs (default: CPU only); P = parallel cells.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=code PYTHONHASHSEED=0 N_FEATURES=36
PY=.venv/bin/python
$PY code/collect.py
$PY code/report_data.py                # -> results/report/{cv,board,rate}.csv
$PY code/paper/make_tables.py          # tables -> results/report/*.tex; Pareto and SHAP figures -> results/figs
$PY code/paper/cmfigs.py               # confusion matrices
