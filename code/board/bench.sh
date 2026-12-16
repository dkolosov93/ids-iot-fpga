#!/usr/bin/env bash
# From this PC (the Krias sit on its LAN): push one exported cell to a KV260, benchmark it, pull the JSON back.
#   code/board/bench.sh ps  models/board/task8/none__lgbm     classical pipeline on the A53 (any cell)
#   code/board/bench.sh ps  models/board/task8/mrmr__cnn      cnn cell: whole net on the A53 + its preprocess alone
#   code/board/bench.sh psc models/board/task8/none__lgbm     same cell in C (export_c.py), single thread
#   code/board/bench.sh dpu models/board/task8/mrmr__cnn      needs overlay dpu_b4096 (HP 300 MHz) loaded
#   code/board/bench.sh npu models/board/task8/mrmr__cnn      needs overlay zu_npu_ip_1104 loaded
#   code/board/bench.sh finn models/board/task8/none__cnn_finn needs the cell's FINN overlay (code/finn_build/)
#   code/board/bench.sh pltree models/board/task8/none__lgbm   needs overlay pltrees_multi / pltrees_single (models/pl_trees/)
# -> results/board/{ps,psc,dpu,npu,finn,pltree}/task{t}_{fs}__{model}*.json
# Never loads an overlay: load it on the board first (bench_all.sh / bench_session.sh do).
# Every result JSON gets the board's readback appended (board_alias = KV260_HOST; hw.sh: board, overlays, PL clocks, SoC temperature) and comes
# with the runner's per-row predictions (<json stem>_pred.i32, int32). A runner that exits non-zero (agreement or
# repeat check failed, compile error) still has its JSON pulled, then bench.sh exits with that status: never masked.
set -euo pipefail
KV260_HOST=${KV260_HOST:-root@kv260}  # ssh target of the board (also stamped as board_alias)
KV260_DIR=${KV260_DIR:-/home/root/ids}    # project directory on the board
DPU_INC=${DPU_INC:-/home/kv260_benchmark/cpu_ops/inc}  # Vitis AI 3.5 headers on the board (run_dpu.cpp)
DEV=${1:?ps|psc|dpu|npu|finn}; CELL=${2%/}; B=$KV260_HOST; R=$KV260_DIR
NAME=$(basename "$(dirname "$CELL")")_$(basename "$CELL"); BC=$R/cells/$NAME; OUT=results/board/$DEV
mkdir -p "$OUT"
exec 9>"results/.board_bench.$B.lock"; flock -w 7200 9
SSH="ssh -o BatchMode=yes $B"
# board CPU busy <= 5 % (code/board/busy.sh: also 100 while any benchmark runner is alive)
while b=$($SSH 'sh -s' < code/board/busy.sh) && [ "${b:-100}" -gt 5 ]; do echo "board busy $b %, waiting" >&2; sleep 20; done
$SSH "rm -rf $BC && mkdir -p $BC"  # no stale snapshot / xmodel files from an earlier push
tar cf - --exclude __pycache__ -C code board libs | $SSH "tar xf - -C $R"
pull() { for f in "$@"; do scp -q "$B:$BC/$f" "$OUT/${NAME}_$f"; done; }
fresh() { for f in "$@"; do rm -f "$OUT/${NAME}_$f" "$OUT/${NAME}_${f%.json}_pred.i32"; done; }  # a step that fails must not leave an older result behind
# class index of Benign (meta.json; 34 classes: BenignTraffic is not class 0) -> the runners' benign recall
BENIGN=$(python3 -c 'import json, sys; print(next(i for i, c in enumerate(json.load(open(sys.argv[1]))["classes"]) if c.startswith("Benign")))' "$CELL/meta.json")
# readback into the pulled JSON, with the ssh target: Krias all report hostname petalinux, so "board" cannot tell them apart
hw() { local h; h=$($SSH "sh $R/board/hw.sh"); sed -i "\$ s/}\$/, \"board_alias\": \"$B\", $h}/" "$OUT/${NAME}_$1"; }
# step OUT CMD: CMD on the board (PRED_OUT next to OUT), its JSON line -> OUT, pulled with the predictions and the
# readback whatever CMD's exit status; then that status (the remote side has no pipefail: test $? explicitly)
step() {
  local o=$1 rc=0; shift
  $SSH "export PRED_OUT=$BC/${o%.json}_pred.i32 BENIGN=$BENIGN; { $*; } > $BC/$o.log; rc=\$?; grep '^{' $BC/$o.log > $BC/$o; exit \$rc" || rc=$?
  pull "$o"; [ -s "$OUT/${NAME}_$o" ] && hw "$o"
  scp -q "$B:$BC/${o%.json}_pred.i32" "$OUT/${NAME}_${o%.json}_pred.i32" 2>/dev/null || echo "$B: no predictions for $o" >&2
  [ $rc = 0 ] || { echo "$B: $o exited $rc (see $BC/$o.log on the board)" >&2; exit $rc; }
}
# the accelerator runners link ps_c.c's pre-processing (-DPS_C_LIB) and read CELL/c (export_c.py): raw rows in
LIB="gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o"
CFILES=(c/model.bin c/X.f32 c/y.i32 $(cd "$CELL" && ls c/pred.i32 c/input_scale.f32 2>/dev/null || true))  # || true: set -e

case $DEV in
  ps)
    fresh ps.json ps_pre.json
    # own venv: the pickles need numpy 2, the system numpy 1.26 must stay for the VART bindings
    PY=${BOARD_PY:-$R/venv/bin/python3}
    $SSH "$PY -c 'import numpy, pandas, sklearn, joblib, torch, xgboost, lightgbm'" \
      || { echo "$B: python3 lacks a package the pickled pipelines import (see the cell's env.json)" >&2; exit 1; }
    files=(pipeline.joblib X_test.npy y_test.npy); [ -f "$CELL/preprocess.joblib" ] && files+=(preprocess.joblib)
    tar cf - -C "$CELL" "${files[@]}" | $SSH "tar xf - -C $BC"
    $SSH "cd $R && BENIGN=$BENIGN PYTHONPATH=$R $PY board/bench_ps.py $BC/pipeline.joblib $BC/X_test.npy --y $BC/y_test.npy --out $BC/ps.json"
    pull ps.json ps_pred.i32; hw ps.json
    if [ -f "$CELL/preprocess.joblib" ]; then
      $SSH "cd $R && PYTHONPATH=$R $PY board/bench_ps.py $BC/preprocess.joblib $BC/X_test.npy --out $BC/ps_pre.json"
      pull ps_pre.json; hw ps_pre.json
    fi ;;
  psc)
    fresh ps_c.json
    tar cf - -C "$CELL" c | $SSH "tar xf - -C $BC"
    step ps_c.json "cd $R && gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -o board/ps_c board/ps_c_eval.c -lm && board/ps_c $BC/c" ;;
  dpu)
    # dpu_b4096 = HP ports at 300 MHz; dpu_b4096_hp100mhz shares its fingerprint, so check the overlay name
    $SSH "ls /sys/kernel/config/device-tree/overlays/ | grep -qx dpu_b4096_image_1" \
      || { echo "$B: overlay dpu_b4096 (HP 300 MHz) not loaded" >&2; exit 1; }
    fresh dpu.json dpu_cpp.json xdputil.txt
    tar cf - -C "$CELL" dpu/cnn.xmodel test_pre.npy y_test.npy "${CFILES[@]}" | $SSH "tar xf - -C $BC"
    $SSH "cd $R && python3 board/run_dpu.py $BC/dpu/cnn.xmodel $BC/test_pre.npy $BC/y_test.npy --out $BC/dpu.json"
    pull dpu.json; hw dpu.json
    step dpu_cpp.json "cd $R/board && $LIB && g++ -O3 -mcpu=cortex-a53 -std=c++17 -I$DPU_INC -o run_dpu run_dpu.cpp \
      ps_c_lib.o -lvitis_ai_library-runner_helper -lvart-runner -lxir -lglog -lm && ./run_dpu $BC/dpu/cnn.xmodel $BC/c"
    # B4096 overlay: one thread only
    $SSH "timeout 300 xdputil benchmark $BC/dpu/cnn.xmodel 1 > $BC/xdputil.txt 2>&1" || echo "xdputil benchmark failed" >&2
    pull xdputil.txt ;;
  npu)
    $SSH "ls /sys/kernel/config/device-tree/overlays/ | grep -q zu_npu_ip_1104_image_1" \
      || { echo "$B: overlay zu_npu_ip_1104 not loaded" >&2; exit 1; }
    fresh npu.json npu_cpp.json npu_bench.txt
    tar cf - -C "$CELL" npu/snapshot test_pre.npy y_test.npy "${CFILES[@]}" | $SSH "tar xf - -C $BC"
    ENV='source /etc/vai.sh "" 2>/dev/null; export NPU_XCLBIN_PATH=/lib/firmware/xilinx/zu_npu_ip_1104/x_plus_ml.xclbin NPU_IP=ZU_NPU_IP_1104;
      for u in /sys/class/uio/uio*; do case "$(cat $u/name)" in npu_zynqmp_0|npu_zynqmp_0@*) ln -sf $(basename $u) /dev/npu_zynqmp_0;; esac; done'
    $SSH "$ENV; cd $R && python3 board/run_npu.py $BC/npu/snapshot $BC/test_pre.npy $BC/y_test.npy --out $BC/npu.json"
    pull npu.json; hw npu.json
    step npu_cpp.json "$ENV; cd $R/board && $LIB && g++ -O3 -mcpu=cortex-a53 -std=c++17 -o run_npu run_npu.cpp ps_c_lib.o -lvart_ml_runner -lm \
      && ./run_npu $BC/npu/snapshot $BC/c"
    $SSH "$ENV; cd $R && timeout 180 python3 board/npu_bench.py --snapshot $BC/npu/snapshot --secs 60 > $BC/npu_bench.txt 2>&1" \
      || echo "npu_bench failed" >&2
    pull npu_bench.txt ;;
  finn)
    # FINN 4-bit net on the PL (overlay built with code/finn_build/), C driver, no PYNQ
    t=${NAME#task}; OV=finn_ids${t%%_*}  # task8_none__cnn_finn -> finn_ids8
    case $NAME in *__cnn_finn300) OV=${OV}_300 ;; esac  # same net built at 300 MHz -> finn_ids8_300
    [ -f "$CELL/overlay" ] && OV=$(cat "$CELL/overlay")  # full grid: each cell names its overlay (finn_8_relieff_mlp_300)
    $SSH "ls /sys/kernel/config/device-tree/overlays/ | grep -q ^${OV}_image" \
      || { echo "$B: overlay $OV not loaded" >&2; exit 1; }
    fresh finn_cpp.json
    tar cf - -C "$CELL" "${CFILES[@]}" | $SSH "tar xf - -C $BC"
    step finn_cpp.json "cd $R/board && $LIB && g++ -O3 -mcpu=cortex-a53 -std=c++17 -o run_finn run_finn.cpp ps_c_lib.o -lm \
      && ./run_finn $BC/c" ;;
  pltree)
    fresh pltree_cpp.json
    # PL tree engine: overlay pltrees_multi or pltrees_single, by the cell's image
    PL=models/pl_trees/$(basename "$(dirname "$CELL")")/$(basename "$CELL")
    IMG=$(cd "$PL" && ls image_*.u64); OV=pltrees_$(basename "$IMG" .u64 | sed 's/^image_//')
    $SSH "ls /sys/kernel/config/device-tree/overlays/ | grep -q ^${OV}_image" \
      || { echo "$B: overlay $OV not loaded" >&2; exit 1; }
    $SSH "mkdir -p $BC/c $BC/pl"
    tar cf - -C "$CELL/c" model.bin X.f32 y.i32 | $SSH "tar xf - -C $BC/c"
    tar cf - -C "$PL" "$IMG" thr.bin pred.i32 | $SSH "tar xf - -C $BC/pl"
    step pltree_cpp.json "cd $R/board && $LIB && g++ -O3 -mcpu=cortex-a53 -std=c++17 -ffp-contract=off -o run_pltree run_pltree.cpp \
      ps_c_lib.o -lm && ./run_pltree $BC" ;;
  *) echo "usage: $0 ps|psc|dpu|npu|finn|pltree CELL" >&2; exit 2 ;;
esac
echo "done $DEV $NAME -> $OUT"
