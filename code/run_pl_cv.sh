#!/usr/bin/env bash
# 10-fold CV of the PL-sized tree twins, the same run_cv.py call as run_grid.sh.
# Resumable (run_cv.py skips a cell whose summary.json has the same cell_hash); CPU only; does not run collect.py
# (summary.csv is left to the main grid). FS none: REPEATS x 10-fold, as in run_grid.sh.
#   code/run_pl_cv.sh [P=1]                      from the repository root
set -euo pipefail
mkdir -p results; exec 8>results/.pl_cv.lock; flock 8  # one run at a time
P=${1:-1}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
export PYTHONHASHSEED=0  # str hashing is fixed at interpreter start (run_cv.py re-execs if this is missing)
WRAP="nice -n 19"; command -v numactl >/dev/null && WRAP="$WRAP numactl --interleave=all"
FS="none relieff lasso mrmr pca ae"
REPEATS=${REPEATS:-3}
declare -A LEAVES=([2]=1024 [8]=1024 [34]=256)  # rf_pl / et_pl max_leaf_nodes (8-bit leaf probs at 8 / 34)
cells() {
  for t in 2 8 34; do for f in $FS; do for m in rf_pl et_pl; do
    echo "$t $f $m model_params.$m.max_leaf_nodes=${LEAVES[$t]}"; done; done; done
  echo "34 lgbm_gain xgb_pl _"
  for f in $FS; do for m in lgbm_pl xgb_pl; do echo "34 $f $m _"; done; done
}
# "_" = no extra override: xargs -L1 joins a line ending in a blank with the next one
cells | while read -r t f m extra; do
  rep=_; [ "$f" = none ] && rep="++cv.repeats=$REPEATS"
  echo "$t $f $m $extra $rep"
done | xargs -P "$P" -L1 sh -c '
  x=$3; [ "$x" = _ ] && x=
  r=$4; [ "$r" = _ ] && r=
  '"$WRAP"' .venv/bin/python code/run_cv.py task=$0 fs=$1 model=$2 $x $r >/dev/null 2>&1 \
    && echo "done task=$0 fs=$1 model=$2" \
    || echo "FAILED task=$0 fs=$1 model=$2 (see results/cv/task$0/$1__$2/run_cv.log)"'
