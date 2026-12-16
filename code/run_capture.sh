#!/usr/bin/env bash
# Capture-file check, binary task: 4-fold CV (one of the 4 benign capture files per test fold), rows of one source
# capture file in one fold, against plain stratified 4-fold on the same cells. 15 of 34 classes come from a single
# capture file, so 8 / 34 classes cannot be split by capture (stated as a limitation). Resumable (cell_hash).
#   GPUS="0" code/run_capture.sh [P=6]
set -euo pipefail
P=${1:-6}
read -r -a GPU_LIST <<< "${GPUS:-}"
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4} PYTHONHASHSEED=0
WRAP="nice -n 19"; command -v numactl >/dev/null && WRAP="$WRAP numactl --interleave=all"
i=0
for arm in capture plain; do for m in lgbm xgb dnn; do
  gpu=-; [ ${#GPU_LIST[@]} -gt 0 ] && gpu=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}; i=$((i + 1))
  echo "$gpu $arm $m"
done; done | xargs -P "$P" -L1 sh -c '
  g=$0; [ "$g" = - ] && g=
  c=false; [ "$1" = capture ] && c=true
  CUDA_VISIBLE_DEVICES=$g '"$WRAP"' .venv/bin/python code/run_capture.py task=2 fs=none model=$2 +capture_grouped=$c \
    +capture_groups=dataset/processed/capture_group.npy cv.folds=4 ++cv.repeats=3 hydra.run.dir=results/cv_capture4/$1/task2/none__$2 >/dev/null 2>&1 \
    && echo "done $1 $2" || echo "FAILED $1 $2"'
