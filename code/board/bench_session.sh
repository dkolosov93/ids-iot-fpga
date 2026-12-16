#!/usr/bin/env bash
# From this PC, in a board root (models/, results/, code/): the whole KV260 session in one go, board lock held throughout.
#   arm dpu npu   code/board/bench_all.sh (A53 Python + C, DPU, NPU, each with power)
#   finn          every models/board/task*/*_finn<MHz> cell: install its overlay (models/finn_overlays/<ov>/, named in
#                 CELL/overlay) into /lib/firmware/xilinx, load it, idle power, bench + power, unload, remove the firmware
#   pltree        code/board/bench_pltree.sh (md5 re-check against TRAIN_HOST if set, then the PL tree cells)
#   code/board/bench_session.sh [arm dpu npu finn pltree]   default: all, in that order
# Log: results/board/session_<stamp>.log
set -uo pipefail  # no -e: one failing cell must not stop the rest; failures are listed at the end
KV260_HOST=${KV260_HOST:-root@kv260}  # ssh target of the board (also stamped as board_alias)
KV260_DIR=${KV260_DIR:-/home/root/ids}    # project directory on the board
B=$KV260_HOST; SSH="ssh -o BatchMode=yes $B"; FAIL=()
mkdir -p results/board; LOG=results/board/session_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
exec 6>"$PWD/results/.board_bench.session.lock"
echo "$(date +%T) waiting for the board lock"; flock 6; echo "$(date +%T) lock held"
run() { echo "$(date +%T) $*"; "$@" || FAIL+=("$*"); }
idle_wait() { local b; while b=$($SSH 'sh -s' < code/board/busy.sh) && [ "${b:-100}" -gt 5 ]; do echo "busy $b %, waiting"; sleep 20; done; }
m() { idle_wait; run "$@"; }
clean() { $SSH "rm -rf $KV260_DIR/cells $KV260_DIR/pw"; }
finn() {
  local c ov
  for c in $(ls -d models/board/task*/*_finn[0-9]* | sort); do
    ov=$(cat "$c/overlay"); [ -d "models/finn_overlays/$ov" ] || { FAIL+=("no overlay files $ov"); continue; }
    $SSH "mkdir -p /lib/firmware/xilinx/$ov" && tar cf - -C "models/finn_overlays/$ov" "$ov.bit.bin" "$ov.dtbo" shell.json \
      | $SSH "tar xf - -C /lib/firmware/xilinx/$ov" || { FAIL+=("firmware $ov"); continue; }
    $SSH "xmutil unloadapp >/dev/null 2>&1; xmutil loadapp $ov >/dev/null 2>&1; sleep 3"
    if $SSH "ls /sys/kernel/config/device-tree/overlays/ | grep -q ^${ov}_image"; then
      echo "$(date +%T) == overlay $ov"; m code/board/bench.sh finn "$c"; m code/board/power.sh finn "$c"
    else FAIL+=("overlay $ov did not load"); fi
    clean; $SSH "xmutil unloadapp >/dev/null 2>&1; rm -rf /lib/firmware/xilinx/$ov"  # board disk is small: one overlay at a time
  done
}
for s in "${@:-arm dpu npu finn pltree}"; do for st in $s; do case $st in
  arm|dpu|npu) run code/board/bench_all.sh "$st" ;;
  finn) finn ;;
  pltree) SKIP_LOCKS=1 run code/board/bench_pltree.sh multi single ;;  # the _pl cells already ran on the A53 in arm
  *) echo "unknown stage $st"; FAIL+=("stage $st") ;;
esac; done; done
$SSH "xmutil unloadapp >/dev/null 2>&1"; clean
echo "$(date +%T) SESSION DONE, ${#FAIL[@]} failed"; printf 'FAILED %s\n' "${FAIL[@]}"
