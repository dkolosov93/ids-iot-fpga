#!/usr/bin/env bash
# From this PC: every exported cell on the KV260, ARM then DPU then NPU, with power. Switches overlays itself.
#   code/board/bench_all.sh [arm|dpu|npu ...]        default: all three, in that order
# ARM: Python pipeline for every cell (+ ps_c where export_c.py wrote c/), no overlay loaded.
# DPU / NPU: the mlp / dnn / cnn cells that deploy_dpu.py / deploy_npu.py compiled.
set -uo pipefail  # no -e: one failing cell must not stop the rest; failures are listed at the end
KV260_HOST=${KV260_HOST:-root@kv260}  # ssh target of the board (also stamped as board_alias)
KV260_DIR=${KV260_DIR:-/home/root/ids}    # project directory on the board
B=$KV260_HOST; SSH="ssh -o BatchMode=yes $B"; FAIL=()
run() { "$@" || FAIL+=("$*"); }
overlay() {
  $SSH "xmutil unloadapp >/dev/null 2>&1; ${1:+xmutil loadapp $1 >/dev/null 2>&1;} sleep 3"
  echo "== overlay ${1:-none}"
}
clean() { $SSH "rm -rf $KV260_DIR/cells $KV260_DIR/pw"; }  # board has ~3.6 GB free disk
for stage in "${@:-arm dpu npu}"; do for s in $stage; do
  case $s in
    arm) overlay ""; run code/board/power.sh idle none
         for c in models/board/task*/*/; do
           case $c in *_finn*/) continue ;; esac  # FINN cells (cnn / mlp / dnn, *_finn300: no pipeline.joblib) run on the PL only (bench.sh finn)
           # pipelines over 3 GB (34-class rf / et) exceed the board's 3.4 GB RAM; rsync --max-size=3G left them out
           [ -f "$c/pipeline.joblib" ] || { FAIL+=("too big for board: $c"); continue; }
           n=$(basename "$(dirname "$c")")_$(basename "$c")
           # SKIP_BENCHED=1: keep latency/accuracy JSONs already measured (CPU-only), redo only the power windows
           { [ -n "${SKIP_BENCHED:-}" ] && [ -s "results/board/ps/${n}_ps.json" ]; } || run code/board/bench.sh ps "$c"
           run code/board/power.sh ps "$c"
           if [ -d "$c/c" ]; then
             { [ -n "${SKIP_BENCHED:-}" ] && [ -s "results/board/psc/${n}_ps_c.json" ]; } || run code/board/bench.sh psc "$c"
             run code/board/power.sh psc "$c"
           fi
           clean
         done ;;
    dpu) overlay dpu_b4096; run code/board/power.sh idle dpu_b4096
         for c in models/board/task*/*/; do
           [ -f "$c/dpu/cnn.xmodel" ] && { run code/board/bench.sh dpu "$c"; run code/board/power.sh dpu "$c"; clean; }
         done ;;
    npu) overlay zu_npu_ip_1104; run code/board/power.sh idle zu_npu_ip_1104
         for c in models/board/task*/*/; do
           [ -d "$c/npu/snapshot" ] && { run code/board/bench.sh npu "$c"; run code/board/power.sh npu "$c"; clean; }
         done ;;
  esac
done; done
echo "ALL DONE, ${#FAIL[@]} failed"; printf 'FAILED %s\n' "${FAIL[@]}"
