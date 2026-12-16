#!/usr/bin/env bash
# From this PC (project root): the PL-tree board session, in one go:
#   1. the board lock, held for the whole session
#   2. if TRAIN_HOST is set: md5 re-check of every PL file here against the training server's export (images, bin
#      tables, integer predictions); abort on a mismatch
#   3. no overlay: A53 Python (ps) + C (psc) + power for the 8 *_pl cells, and idle power
#   4. overlay pltrees_multi: idle power, then bench + power for the 15 multi cells
#   5. overlay pltrees_single: idle power, then the 3 dt cells
# Every measurement waits for board CPU busy <= 5 % (code/board/busy.sh). Cell folders are removed from the board
# after each cell; the overlay is unloaded at the end. Log: results/board/pltree/session_<stamp>.log
#   code/board/bench_pltree.sh [ps] [multi] [single]         default: all three stages
set -uo pipefail  # no -e: one failing cell must not stop the rest; failures are listed at the end
KV260_HOST=${KV260_HOST:-root@kv260}  # ssh target of the board (also stamped as board_alias)
KV260_DIR=${KV260_DIR:-/home/root/ids}    # project directory on the board
TRAIN_HOST=${TRAIN_HOST:-}  # optional ssh target of the training server for the md5 re-check (unset: skipped)
TRAIN_DIR=${TRAIN_DIR:-ids}  # repository root on the training server
B=$KV260_HOST; SSH="ssh -o BatchMode=yes $B"; FAIL=()
mkdir -p results/board/pltree
LOG=results/board/pltree/session_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

if [ -z "${SKIP_LOCKS:-}" ]; then  # SKIP_LOCKS=1: the caller (bench_session.sh) already holds the lock
  exec 6>"$PWD/results/.board_bench.session.lock"
  echo "$(date +%T) waiting for the board lock"; flock 6; echo "$(date +%T) lock held"
fi

# md5: every image / bin table / prediction file used on the board must equal the training server's export
(cd models/pl_trees && find task* -type f \( -name 'image_*.u64' -o -name thr.bin -o -name pred.i32 \) | sort | xargs md5sum) > "$LOG.md5.local"
if [ -n "$TRAIN_HOST" ]; then
  awk '{print $2}' "$LOG.md5.local" | ssh "$TRAIN_HOST" "cd $TRAIN_DIR/models/pl_trees && xargs md5sum" > "$LOG.md5.train"
  if ! diff -q "$LOG.md5.local" "$LOG.md5.train" >/dev/null || [ ! -s "$LOG.md5.local" ]; then
    echo "md5 MISMATCH between models/pl_trees and $TRAIN_HOST:"; diff "$LOG.md5.local" "$LOG.md5.train"; exit 1
  fi
  echo "md5 ok: $(wc -l < "$LOG.md5.local") files identical to $TRAIN_HOST"
else echo "TRAIN_HOST unset: md5 re-check skipped"; fi

run() { echo "$(date +%T) $*"; "$@" || FAIL+=("$*"); }
idle_wait() {  # board CPU busy <= 5 % before every measurement
  local b; while b=$($SSH 'sh -s' < code/board/busy.sh) && [ "${b:-100}" -gt 5 ]; do echo "busy $b %, waiting"; sleep 20; done
}
m() { idle_wait; run "$@"; }
overlay() {
  $SSH "xmutil unloadapp >/dev/null 2>&1; ${1:+xmutil loadapp $1 >/dev/null 2>&1;} sleep 3"
  if [ -n "$1" ]; then $SSH "ls /sys/kernel/config/device-tree/overlays/ | grep -q ^${1}_image" || { FAIL+=("overlay $1 did not load"); return 1; }; fi
  echo "$(date +%T) == overlay ${1:-none}"
}
install_fw() {  # the overlay files where xmutil looks for them (same layout as finn_ids*)
  $SSH "mkdir -p /lib/firmware/xilinx/$1" && \
    tar cf - -C "models/pl_trees/overlays/$1" "$1.bit.bin" "$1.dtbo" shell.json | $SSH "tar xf - -C /lib/firmware/xilinx/$1"
}
clean() { $SSH "rm -rf $KV260_DIR/cells $KV260_DIR/pw"; }
PL_CELLS=$(ls -d models/board/task*/none__*_pl | sort)
cells_of() { for p in models/pl_trees/task*/*/image_"$1".u64; do echo "models/board/$(basename "$(dirname "$(dirname "$p")")")/$(basename "$(dirname "$p")")"; done | sort; }

for s in "${@:-ps multi single}"; do for stage in $s; do case $stage in
  ps) overlay "" && m code/board/power.sh idle pltree_none
      for c in $PL_CELLS; do
        m code/board/bench.sh ps "$c"; m code/board/power.sh ps "$c"
        m code/board/bench.sh psc "$c"; m code/board/power.sh psc "$c"; clean
      done ;;
  multi|single)
      install_fw "pltrees_$stage" || { FAIL+=("firmware pltrees_$stage"); continue; }
      overlay "pltrees_$stage" || continue
      m code/board/power.sh idle "pltrees_$stage"
      for c in $(cells_of "$stage"); do m code/board/bench.sh pltree "$c"; m code/board/power.sh pltree "$c"; clean; done ;;
esac; done; done
overlay ""; clean
echo "$(date +%T) ALL DONE, ${#FAIL[@]} failed"; printf 'FAILED %s\n' "${FAIL[@]}"
