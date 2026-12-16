#!/usr/bin/env bash
# Step 2: 10-fold CV grid (3 tasks x 6 FS x 14 models + 4-bit nets), PL-sized trees, leakage and duplicate
# checks, capture-file check, operating points, statistics. Days on one GPU server; resumable.
# Run from the repository root. GPUS="0 1" uses those GPUs (default: CPU only); P = parallel cells.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=code PYTHONHASHSEED=0 N_FEATURES=36
PY=.venv/bin/python
P=${P:-8}
code/run_grid.sh $P
LIT=0 MODELS="cnn_finn mlp_finn dnn_finn" PY=.venv-finn/bin/python code/run_grid.sh $P
code/run_pl_cv.sh $P
code/run_leaky.sh 3 $P                 # SMOTE before the split -> results/cv_leaky
FLAG=grouped code/run_leaky.sh 3 $P    # identical rows in one fold -> results/cv_grouped
[ -f dataset/processed/capture_group.npy ] && code/run_capture.sh $P   # -> results/cv_capture4
$PY code/op_point.py none__lgbm none__xgb none__rf_pl none__mlp none__dnn   # -> results/operating_point
$PY code/stats.py 5                    # corrected t-tests, Holm -> results/stats
$PY code/collect.py                    # -> results/cv/summary.csv
# 39-feature models (with the window-length features; Number SHAP share and the counterfactual of Sections 5.2, 6):
N_FEATURES=39 OUT=results/cv_39 code/run_grid.sh $P ++drop_window=false
N_FEATURES=39 $PY code/collect.py results/cv_39
N_FEATURES=39 $PY code/window_artefact.py   # -> results/window_artefact
