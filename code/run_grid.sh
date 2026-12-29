#!/usr/bin/env bash
# The 3 tasks x 6 FS x 14 models grid. FS none runs REPEATS x 10-fold CV
# (seeds 42, 43, ...). Resumable: run_cv.py skips a cell whose summary.json has the same cell_hash (config + code + data).
# From the project root:
#   code/run_grid.sh [P=1] [extra hydra overrides...]          local: lowest priority, CPU only, 2 threads
#   GPUS="0" THREADS=4 code/run_grid.sh 32       GPU server (GPUS: space-separated ids, default: CPU only)
#   MODELS="cnn_finn mlp_finn dnn_finn" PY=.venv-finn/bin/python code/run_grid.sh 18   Brevitas cells (FINN venv):
#     run after the main grid, same OUT; the board / evasion / adv_train cells need these 36-feature refits too
#   all 39 features (supplementary): N_FEATURES=39 OUT=results/cv_39 code/run_grid.sh 32 ++drop_window=false
# collect.py keeps only summaries with a cell_hash and n_features == N_FEATURES (default 36)
set -euo pipefail
P=${1:-1}; shift || true
read -r -a GPU_LIST <<< "${GPUS:-}"
export OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} OPENBLAS_NUM_THREADS=${THREADS:-2}
export PYTHONHASHSEED=0  # str hashing is fixed at interpreter start (run_cv.py re-execs if this is missing)
WRAP="nice -n 19"; command -v numactl >/dev/null && WRAP="$WRAP numactl --interleave=all"
FS=${FS:-"none relieff lasso mrmr pca ae"}
MODELS=${MODELS:-"lr nb knn svm_linear svm_poly svm_rbf dt rf et xgb lgbm mlp dnn cnn"}
PY=${PY:-.venv/bin/python}
OUT=${OUT:-results/cv}; REPEATS=${REPEATS:-3}
cells() {
  for t in 2 8 34; do for f in $FS; do for m in $MODELS; do echo "$t $f $m"; done; done; done
}
i=0
cells | while read -r t f m; do
  rep=_; [ "$f" = none ] && rep="++cv.repeats=$REPEATS"
  gpu=-; [ ${#GPU_LIST[@]} -gt 0 ] && gpu=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
  i=$((i + 1))
  echo "$gpu $t $f $m $rep"  # gpu "-" = CPU only, rep "_" = no override
done | xargs -P "$P" -L1 sh -c '
  g=$0; [ "$g" = - ] && g=
  r=$4; [ "$r" = _ ] && r=
  CUDA_VISIBLE_DEVICES=$g '"$WRAP $PY"' code/run_cv.py task=$1 fs=$2 model=$3 $r \
    hydra.run.dir='"$OUT"'/task$1/$2__$3 '"$*"' >/dev/null 2>&1 \
    && echo "done task=$1 fs=$2 model=$3" \
    || echo "FAILED task=$1 fs=$2 model=$3 (see '"$OUT"'/task$1/$2__$3/run_cv.log)"'
.venv/bin/python -c "import sys; sys.path.insert(0, 'code'); import collect; from pathlib import Path; collect.main(Path('$OUT'))"
