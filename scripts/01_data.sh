#!/usr/bin/env bash
# Step 1: CICIoT2023 CSVs -> the 310,886-row sample, duplicate audit and capture-file groups.
# Run from the repository root. GPUS="0 1" uses those GPUs (default: CPU only); P = parallel cells.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=code PYTHONHASHSEED=0 N_FEATURES=36
PY=.venv/bin/python
$PY code/prepare_data.py               # dataset/raw/CICIoT2023/*.csv -> dataset/processed/ciciot2023.parquet
$PY code/dup_audit.py                  # -> results/dup_audit.json
if ls dataset/raw/CICIoT2023_perattack/*/*.csv >/dev/null 2>&1; then
  $PY code/build_capture_groups.py     # per-attack CSV release -> dataset/processed/capture_group.npy
else
  echo "per-attack CSVs not found: skipping the capture-file groups (only needed for step 2's capture check)"
fi
# optional check against the released index: $PY code/sample_index.py   (rewrites data/sample_index.csv.gz)
