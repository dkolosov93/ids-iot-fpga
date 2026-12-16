#!/usr/bin/env bash
# Creates the two Python environments of the project with uv (https://docs.astral.sh/uv/), from the repository root:
#   .venv       Python 3.13: data, CV grid, SHAP, evasion, model export, tables and figures
#   .venv-finn  Python 3.12: Brevitas 4-bit networks and their QONNX export for FINN (also shap_w4.py, faith.py w4)
# The torch wheels are the CUDA builds used for the paper; they also run on a CPU-only machine.
#   env/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu129 -r env/requirements.txt
uv venv --python 3.12 .venv-finn
uv pip install --python .venv-finn/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu124 -r env/requirements-finn.txt
echo "done: .venv and .venv-finn"
