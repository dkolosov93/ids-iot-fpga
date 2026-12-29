#!/usr/bin/env bash
# Table hwext: 10-packet subset (fold-0, task 2) of the five binary cells, bench + power. Run from the repository root.
set -uo pipefail
KV260_HOST=${KV260_HOST:-root@kv260}  # ssh target of the board (also stamped as board_alias)
KV260_DIR=${KV260_DIR:-/home/root/ids}    # project directory on the board
B=$KV260_HOST; SSH="ssh -o BatchMode=yes $B"; FAIL=()
LOG=results/board/session_w10_$(date +%Y%m%d_%H%M%S).log; exec > >(tee -a "$LOG") 2>&1
exec 6>"$PWD/results/.board_bench.session.lock"
echo "$(date +%T) waiting for the board lock"; flock 6; echo "$(date +%T) lock held"
run() { echo "$(date +%T) $*"; "$@" || FAIL+=("$*"); }
clean() { $SSH "rm -rf $KV260_DIR/cells $KV260_DIR/pw"; }
ov() { $SSH "xmutil unloadapp >/dev/null 2>&1; ${1:+xmutil loadapp $1 >/dev/null 2>&1;} sleep 3"; $SSH "ls /sys/kernel/config/device-tree/overlays/"; }
W=models/board_w10/task2
ov ""; run code/board/bench.sh psc $W/none__lgbm_w10; run code/board/power.sh psc $W/none__lgbm_w10; clean
o=$(cat $W/lasso__dnn_finn250_w10/overlay)
$SSH "mkdir -p /lib/firmware/xilinx/$o" && tar cf - -C models/finn_overlays/$o $o.bit.bin $o.dtbo shell.json | $SSH "tar xf - -C /lib/firmware/xilinx/$o"
ov $o; run code/board/bench.sh finn $W/lasso__dnn_finn250_w10; run code/board/power.sh finn $W/lasso__dnn_finn250_w10; clean
ov ""; $SSH "rm -rf /lib/firmware/xilinx/$o"
ov dpu_b4096; run code/board/bench.sh dpu $W/none__dnn_w10; run code/board/power.sh dpu $W/none__dnn_w10; clean
ov zu_npu_ip_1104; run code/board/bench.sh npu $W/none__dnn_w10; run code/board/power.sh npu $W/none__dnn_w10; clean
$SSH "mkdir -p /lib/firmware/xilinx/pltrees_multi" && tar cf - -C models/pl_trees/overlays/pltrees_multi pltrees_multi.bit.bin pltrees_multi.dtbo shell.json | $SSH "tar xf - -C /lib/firmware/xilinx/pltrees_multi"
ov pltrees_multi; run code/board/bench.sh pltree $W/none__lgbm_w10; run code/board/power.sh pltree $W/none__lgbm_w10; clean
ov ""
echo "$(date +%T) W10 DONE, ${#FAIL[@]} failed"; printf 'FAILED %s\n' "${FAIL[@]}"
