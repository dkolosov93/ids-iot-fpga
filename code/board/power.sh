#!/usr/bin/env bash
# From this PC: SOM power (INA260 u14 = VCC_SOM) on a KV260 while one cell classifies flows one at a time. Every
# mode loops the same one-row e2e step its latency runner times (bench.sh), in one process, and pwr.sh samples only
# during that loop (PWR_MARK), so loading the model is never in the window.
#   code/board/power.sh idle LABEL                          nothing running, under whatever overlay is loaded
#   code/board/power.sh ps   models/board/task8/mrmr__svm_rbf  Python pipeline, bench_ps.py --loop
#   code/board/power.sh psc  models/board/task8/none__lgbm  ps_c CELL/c SECS (1 A53 thread)
#   code/board/power.sh dpu  models/board/task8/none__cnn   run_dpu ... SECS (overlay dpu_b4096)
#   code/board/power.sh npu  models/board/task8/none__cnn   run_npu ... SECS (overlay zu_npu_ip_1104)
#   code/board/power.sh finn models/board/task8/none__cnn_finn  run_finn ... SECS (overlay of CELL/overlay)
#   code/board/power.sh pltree models/board/task8/none__lgbm  run_pltree CELL SECS (overlay pltrees_multi / _single)
# Protocol v2 (one cell, one session, overlay loaded throughout): a warm idle window (IDLE_SECS, default 10 s) right
# before and right after each of REPS (default 3) workload windows of SECS (default 20) s, interleaved:
#   idle, work, idle, work, idle, work, idle
# -> results/board/power/<task_cell>_<mode>.jsonl, one pwr.sh line per window with "kind": "idle" | "work" (work
#    lines add the runner's loop_rows / loop_s; every line has "board_alias": KV260_HOST); report_data.py averages, takes the spread and pairs every cell with
#    its own bracketing idles. Each line carries timestamped samples, PL clocks, temperature (pwr.sh, hw.sh).
# P(f) at fixed request rates (paced in the runner, PACE_HZ): RATES="100 1000 3000 10000" adds one paced window per
#    rate, each followed by an idle, -> <task_cell>_<mode>_rate.jsonl ("kind": "rate", "pace_hz"). REPS=0 skips the
#    main windows (P(f) only, for selected cells).
set -euo pipefail
KV260_HOST=${KV260_HOST:-root@kv260}  # ssh target of the board (also stamped as board_alias)
KV260_DIR=${KV260_DIR:-/home/root/ids}    # project directory on the board
DPU_INC=${DPU_INC:-/home/kv260_benchmark/cpu_ops/inc}  # Vitis AI 3.5 headers on the board (run_dpu.cpp)
MODE=${1:?idle|ps|psc|dpu|npu|finn|pltree}; CELL=${2%/}; B=$KV260_HOST; R=$KV260_DIR
T=${SECS:-20}; IT=${IDLE_SECS:-10}; REPS=${REPS:-3}; RATES=${RATES:-}
OUT=results/board/power; mkdir -p "$OUT"
exec 9>"results/.board_bench.$B.lock"; flock -w 7200 9
SSH="ssh -o BatchMode=yes $B"
# board CPU busy <= 5 % (code/board/busy.sh: also 100 while any benchmark runner is alive)
while b=$($SSH 'sh -s' < code/board/busy.sh) && [ "${b:-100}" -gt 5 ]; do echo "board busy $b %, waiting" >&2; sleep 20; done
tar cf - --exclude __pycache__ -C code board libs | $SSH "tar xf - -C $R"
# the accelerator runners link ps_c.c's pre-processing (-DPS_C_LIB) and read CELL/c (export_c.py): raw rows in
LIB="gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o"
# idle window: marked 2 s after the ssh login, so the login's own CPU burst is not sampled
idle_cmd() { echo "export PWR_MARK=$1/mark; sh $R/board/pwr.sh sh -c 'sleep 2; touch $1/mark; sleep $2; rm -f $1/mark'"; }
if [ "$MODE" = idle ]; then
  rm -f "$OUT/${CELL}_idle.json"  # never leave an older result behind
  $SSH "mkdir -p $R/pw && $(idle_cmd $R/pw "$T")" | sed "s/^{/{\"board_alias\": \"$B\", /" > "$OUT/.tmp.$$"
  [ -s "$OUT/.tmp.$$" ] || { rm -f "$OUT/.tmp.$$"; echo "power.sh idle $CELL: no output" >&2; exit 1; }
  mv "$OUT/.tmp.$$" "$OUT/${CELL}_idle.json"; cat "$OUT/${CELL}_idle.json"; exit
fi
NAME=$(basename "$(dirname "$CELL")")_$(basename "$CELL"); BC=$R/pw/$NAME
$SSH "rm -rf $BC && mkdir -p $BC"
PRE="cd $R/board"  # every window: PRE; pwr.sh RUN (built once by BUILD)
case $MODE in
  ps)
    tar cf - -C "$CELL" pipeline.joblib X_test.npy | $SSH "tar xf - -C $BC"
    PRE="cd $R"; BUILD=true; RUN="env PYTHONPATH=$R venv/bin/python3 board/bench_ps.py $BC/pipeline.joblib $BC/X_test.npy --loop $T" ;;
  psc)
    tar cf - -C "$CELL" c | $SSH "tar xf - -C $BC"
    BUILD="gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -o ps_c ps_c_eval.c -lm"; RUN="$R/board/ps_c $BC/c $T" ;;  # full path: busy.sh matches board/ps_c
  dpu)
    tar cf - -C "$CELL" dpu/cnn.xmodel c/model.bin c/X.f32 c/y.i32 | $SSH "tar xf - -C $BC"
    BUILD="$LIB && g++ -O3 -mcpu=cortex-a53 -std=c++17 -I$DPU_INC -o run_dpu run_dpu.cpp \
      ps_c_lib.o -lvitis_ai_library-runner_helper -lvart-runner -lxir -lglog -lm"; RUN="./run_dpu $BC/dpu/cnn.xmodel $BC/c $T" ;;
  npu)
    tar cf - -C "$CELL" npu/snapshot c/model.bin c/X.f32 c/y.i32 | $SSH "tar xf - -C $BC"
    PRE='source /etc/vai.sh "" 2>/dev/null; export NPU_XCLBIN_PATH=/lib/firmware/xilinx/zu_npu_ip_1104/x_plus_ml.xclbin NPU_IP=ZU_NPU_IP_1104;
      for u in /sys/class/uio/uio*; do case "$(cat $u/name)" in npu_zynqmp_0|npu_zynqmp_0@*) ln -sf $(basename $u) /dev/npu_zynqmp_0;; esac; done;'" cd $R/board"
    BUILD="$LIB && g++ -O3 -mcpu=cortex-a53 -std=c++17 -o run_npu run_npu.cpp ps_c_lib.o -lvart_ml_runner -lm"
    RUN="./run_npu $BC/npu/snapshot $BC/c $T" ;;
  finn)
    tar cf - -C "$CELL" c/model.bin c/X.f32 c/y.i32 c/input_scale.f32 | $SSH "tar xf - -C $BC"
    BUILD="$LIB && g++ -O3 -mcpu=cortex-a53 -std=c++17 -o run_finn run_finn.cpp ps_c_lib.o -lm"; RUN="./run_finn $BC/c $T" ;;
  pltree)
    PL=models/pl_trees/$(basename "$(dirname "$CELL")")/$(basename "$CELL"); IMG=$(cd "$PL" && ls image_*.u64)
    $SSH "mkdir -p $BC/c $BC/pl"
    tar cf - -C "$CELL/c" model.bin X.f32 y.i32 | $SSH "tar xf - -C $BC/c"
    tar cf - -C "$PL" "$IMG" thr.bin pred.i32 | $SSH "tar xf - -C $BC/pl"
    BUILD="$LIB && g++ -O3 -mcpu=cortex-a53 -std=c++17 -ffp-contract=off -o run_pltree run_pltree.cpp ps_c_lib.o -lm"
    RUN="./run_pltree $BC $T" ;;
  *) echo "usage: $0 idle|ps|psc|dpu|npu|finn|pltree CELL" >&2; exit 2 ;;
esac
$SSH "$PRE && $BUILD" >&2 || { echo "power.sh $MODE $CELL: build failed" >&2; exit 1; }
# one window -> one JSON line on stdout: KIND [PACE_HZ]. Work windows merge the runner's {"loop_rows", "loop_s"} line
# (via pwr.sh's stderr) with pwr.sh's power line; a window that prints no power line fails the cell
win() {
  local k=$1 hz=${2:-0} l
  if [ "$k" = idle ]; then l=$($SSH "$(idle_cmd "$BC" "$IT")" | grep -E '^\{"rc"' || true)
  else l=$($SSH "$PRE; export PWR_MARK=$BC/mark PACE_HZ=$hz; sh $R/board/pwr.sh $RUN" 2>&1 | grep -E '^\{"(loop_rows|rc)"' \
             | paste -sd' ' | sed 's/} {/, /' || true); fi
  case $l in *'"rc"'*) ;; *) echo "power.sh $MODE $CELL: $k window gave no power line" >&2; return 1 ;; esac
  case $k in idle) ;; *) case $l in *'"loop_rows"'*) ;; *) echo "power.sh $MODE $CELL: $k window: runner printed no loop line" >&2; return 1 ;; esac ;; esac
  echo "{\"kind\": \"$k\", \"pace_hz\": $hz, \"board_alias\": \"$B\", ${l#\{}"
}
# series FILE KIND [RATES...]: idle, then (window, idle) per rep or rate; FILE only when every window succeeded
series() {
  local f=$1 k=$2 tmp="$OUT/.tmp.$$"; shift 2
  rm -f "$f"  # never leave an older result behind
  win idle > "$tmp" || { rm -f "$tmp"; return 1; }
  for x in "$@"; do { win "$k" "$x" >> "$tmp" && win idle >> "$tmp"; } || { rm -f "$tmp"; return 1; }; done
  mv "$tmp" "$f"; echo "$(grep -c '"kind": "\(work\|rate\)"' "$f") windows -> $f"
}
if [ "$REPS" -gt 0 ]; then series "$OUT/${NAME}_$MODE.jsonl" work $(seq 1 "$REPS" | sed 's/.*/0/') || exit 1; fi
if [ -n "$RATES" ]; then series "$OUT/${NAME}_${MODE}_rate.jsonl" rate $RATES || exit 1; fi
