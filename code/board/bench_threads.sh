#!/usr/bin/env bash
# Multi-threaded DPU / NPU throughput (Section 5.3): the one-flow step with 1 and 4 host threads, batch 1.
# From the repository root: code/board/bench_threads.sh -> results/board/threads.log
# ("preds equal": 1 and 4 threads give the same predictions)
set -euo pipefail
KV260_HOST=${KV260_HOST:-root@kv260}  # ssh target of the board
KV260_DIR=${KV260_DIR:-/home/root/ids}    # project directory on the board
DPU_INC=${DPU_INC:-/home/kv260_benchmark/cpu_ops/inc}  # Vitis AI 3.5 headers on the board
SSH="ssh -o BatchMode=yes $KV260_HOST"; R=$KV260_DIR/threads; M=models/board
mkdir -p results/board; exec > >(tee results/board/threads.log) 2>&1

run() {  # DEV OVERLAY MODEL CELL...
  local dev=$1 ov=$2 model=$3 c; shift 3
  [ "$($SSH 'sh -s' < code/board/busy.sh)" -le 5 ] || { echo "board busy"; exit 1; }
  $SSH "rm -rf $R; mkdir -p $R; xmutil unloadapp >/dev/null 2>&1; xmutil loadapp $ov; sleep 3"
  tar cf - -C code/board npy.hpp ps_c.c ps_c_eval.c run_mt.cpp | $SSH "tar xf - -C $R"
  # ps_c.c keeps its state in file-scope statics: one copy per thread in this build
  $SSH "cd $R && sed -i '20,44s/^static /static __thread /' ps_c.c &&
    gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o &&
    if [ $dev = dpu ]; then g++ -DDPU -O3 -mcpu=cortex-a53 -std=c++17 -I$DPU_INC -o run_mt run_mt.cpp ps_c_lib.o \
      -lvitis_ai_library-runner_helper -lvart-runner -lxir -lglog -lpthread -lm
    else g++ -O3 -mcpu=cortex-a53 -std=c++17 -o run_mt run_mt.cpp ps_c_lib.o -lvart_ml_runner -lpthread -lm; fi"
  for c in "$@"; do
    $SSH "rm -rf $R/m; mkdir $R/m"; tar chf - -C "$M/$c" c "$model" | $SSH "tar xf - -C $R/m"
    $SSH 'bash -s' <<EOF
cd $R
if [ $dev = npu ]; then
  source /etc/vai.sh "" 2>/dev/null; export NPU_XCLBIN_PATH=/lib/firmware/xilinx/$ov/x_plus_ml.xclbin NPU_IP=ZU_NPU_IP_1104
  for u in /sys/class/uio/uio*; do case "\$(cat \$u/name)" in npu_zynqmp_0|npu_zynqmp_0@*) ln -sf \$(basename \$u) /dev/npu_zynqmp_0;; esac; done
fi
for t in 1 4; do
  timeout 90 ./run_mt m/$model m/c \$t 10 p\$t.i32 > o.log 2>&1 && echo "$dev $c \$(grep '^{' o.log)" || { tail -c 300 o.log; exit 1; }
done
cmp p1.i32 p4.i32 && echo "$dev $c preds equal"
EOF
  done
  $SSH "rm -rf $R; xmutil unloadapp >/dev/null 2>&1"
}
run dpu dpu_b4096 dpu/cnn.xmodel task2/ae__cnn task2/none__{mlp,dnn} task{8,34}/none__{mlp,dnn,cnn}
run npu zu_npu_ip_1104 npu/snapshot task2/ae__cnn task2/none__{mlp,dnn} task{8,34}/none__{mlp,dnn,cnn}
