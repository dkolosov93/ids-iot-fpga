#!/usr/bin/env bash
# Step 4: all measurements on the KV260 (latency, throughput, power, energy), from this PC over ssh.
# Board set up as in README.md; KV260_HOST (default root@kv260) and KV260_DIR (default /home/root/ids).
# Run from the repository root. GPUS="0 1" uses those GPUs (default: CPU only); P = parallel cells.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=code PYTHONHASHSEED=0 N_FEATURES=36
PY=.venv/bin/python
code/board/bench_session.sh            # A53 Python + C, DPU, NPU, FINN, PL trees, each with power
code/board/w10_session.sh              # 10-packet rows of the five binary cells (Table 11)
code/board/bench_threads.sh            # DPU and NPU with 1 and 4 threads (Section 5.3)
# feature-extraction cost on the A53 (Section 5.3): PCAP2CSV=... PCAP_DIR=... code/board/fx/fx_board.sh
# FINN resources: python3 code/finn_build/collect_resources.py <build dir> > results/board/pl_resources/finn.csv
