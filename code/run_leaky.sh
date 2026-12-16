#!/usr/bin/env bash
# Leakage experiment: rerun the top-N cells per task (by macro-F1 in results/cv/summary.csv) with SMOTE applied before
# the split (leaky=true), into results/cv_leaky/. Compare against results/cv/ to show what the leaky protocol inflates.
#   GPUS="0" THREADS=4 code/run_leaky.sh [N=3] [P=9]
# FLAG=grouped reruns the same cells with identical feature rows kept in one fold, into results/cv_grouped/.
# Leaky arm: SMOTE on all rows in the in-fold arm's space, then the in-fold pipeline without its SMOTE (libs/models.py).
# Resumable: run_cv.py skips a cell whose summary.json has the same cell_hash.
set -euo pipefail
N=${1:-3}; P=${2:-9}; FLAG=${FLAG:-leaky}
read -r -a GPU_LIST <<< "${GPUS:-}"
export OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2} OPENBLAS_NUM_THREADS=${THREADS:-2}
export PYTHONHASHSEED=0  # str hashing is fixed at interpreter start (run_cv.py re-execs if this is missing)
WRAP="nice -n 19"; command -v numactl >/dev/null && WRAP="$WRAP numactl --interleave=all"
i=0
.venv/bin/python -c "
import pandas as pd
df = pd.read_csv('results/cv/summary.csv')
for _, r in df.sort_values('macro_f1_mean', ascending=False).groupby('task').head($N).iterrows():
    print(r.task, r.fs, r.model)" | while read -r t f m; do
  gpu=-; [ ${#GPU_LIST[@]} -gt 0 ] && gpu=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
  i=$((i + 1))
  echo "$gpu $t $f $m"
done | xargs -P "$P" -L1 sh -c '
  g=$0; [ "$g" = - ] && g=
  x=; case $3 in rf_pl|et_pl) L=1024; [ $1 = 34 ] && L=256; x=model_params.$3.max_leaf_nodes=$L;; esac  # same leaves as run_pl_cv.sh
  CUDA_VISIBLE_DEVICES=$g '"$WRAP"' .venv/bin/python code/run_cv.py task=$1 fs=$2 model=$3 $x '"$FLAG"'=true \
    hydra.run.dir=results/cv_'"$FLAG"'/task$1/$2__$3 >/dev/null 2>&1 \
    && echo "done '"$FLAG"' task=$1 fs=$2 model=$3" || echo "FAILED '"$FLAG"' task=$1 fs=$2 model=$3"'
.venv/bin/python -c "import sys; sys.path.insert(0, 'code'); import collect; from pathlib import Path; collect.main(Path('results/cv_$FLAG'))"
