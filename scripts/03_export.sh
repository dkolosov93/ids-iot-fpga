#!/usr/bin/env bash
# Step 3: fold-0 models of the best cells -> board cells: Python pipelines, C code, PL-tree images, FINN QONNX,
# DPU / NPU compiled networks (Vitis AI containers, see code/sif.sh).
# Run from the repository root. GPUS="0 1" uses those GPUs (default: CPU only); P = parallel cells.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=code PYTHONHASHSEED=0 N_FEATURES=36
PY=.venv/bin/python
$PY code/export_board.py              # -> models/board/task*/<fs>__<model>/
$PY code/export_c.py                   # C runners for the A53 (code/board/ps_c.c)
$PY code/export_pl_trees.py            # integer tree images for the PL tree engine
for t in 2 8 34; do for f in none relieff lasso mrmr pca ae; do for m in cnn_finn mlp_finn dnn_finn; do
  .venv-finn/bin/python code/export_finn.py task=$t fs=$f model=$m   # -> models/finn/ (QONNX for code/finn_build)
done; done; done
for c in models/board/task*/*__cnn; do code/sif.sh dpu python code/deploy_dpu.py "$c"; done
for c in models/board/task*/*__cnn models/board/task*/*__mlp models/board/task*/*__dnn; do
  code/sif.sh npu python3 code/deploy_npu.py "$c"; done
# Next, on the build PC (Vivado / Vitis 2025.2): code/finn_build/README.md (FINN overlays) and
# code/pl_trees/ (build_hls.tcl, build_bit.tcl, mk_overlay.sh) for the PL tree engine.
