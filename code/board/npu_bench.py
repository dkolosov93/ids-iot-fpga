#!/usr/bin/env python3
"""RUNS ON THE KV260. Sustained NPU throughput of one snapshot: one VART runner, zero-copy input, batch as compiled,
inferences back to back for --secs seconds -> frames / seconds. The DPU number is `xdputil benchmark` frames /
60 s with pre-packed INT8 input; this is the NPU counterpart: the input buffer is filled ONCE
(the runner's own zero-copy padding/layout path), so host preprocessing is excluded on both devices.

    source /etc/vai.sh ""; export NPU_XCLBIN_PATH=...; python3 npu_bench.py --snapshot DIR [--secs 60] [--out-zero-copy]

Prints one line: NPUBENCH {"frames":..,"seconds":..,"fps":..,"lat_ms_mean":..,"lat_ms_p50":..,"lat_ms_p99":..}
Throughput only: random input, so no per-row predictions (run_npu.cpp writes those). Random input, like xdputil: NPU time does not depend on activation values (the sparsity skip keys on WEIGHTS).
"""
import argparse
import json
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, "/usr/bin")          # vart_ml_runner.py: reuse its zero-copy input path, do not re-implement it
import numpy as np
import VART
import vart_ml_runner as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--secs", type=float, default=60.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out-zero-copy", action="store_true")
    a = ap.parse_args()
    args = SimpleNamespace(in_native=False, in_zero_copy=True, out_native=False, out_zero_copy=a.out_zero_copy,
                           input_format="from_snapshot", npu_only=False, real_data=False, dump_IOs="",
                           n_stability_test=0, snapshot=[a.snapshot])
    runner = VART.Runner(snapshot_dir=a.snapshot, input_format="from_snapshot", npu_only=False)
    fmts = [runner.input_shape_formats]
    if runner.set_input_zero_copy():
        sys.exit("cannot set zero-copy input (an input is linked to an ONNX node)")
    ddr = [runner.alloc_ddr_bufs()]
    if a.out_zero_copy and runner.set_output_zero_copy():
        sys.exit("cannot set zero-copy output")
    zero_copy = True
    try:
        x = R.process_input(args, [runner], R.gen_rand_inputs([runner], "from_snapshot")[0], fmts, ddr)[0]
    except ValueError:
        # flat (1, d) inputs (IDS mlp / dnn): the zero-copy reorder assumes an image layout and cannot reshape.
        # Fall back to run_npu.py's feed on a fresh runner (input transformed once, outside the timed loop,
        # but each call copies it to the NPU buffer instead of zero-copy).
        zero_copy = False
        runner = VART.Runner(snapshot_dir=a.snapshot, input_format="from_snapshot", npu_only=False)
        shape, typ, fmt = runner.input_shapes[0], runner.input_types[0], runner.input_shape_formats[0]
        x = [R.transform_input_data(np.random.rand(*shape).astype(typ), "from_snapshot", fmt)]
    for _ in range(a.warmup):
        runner(x)
    lat, t0 = [], time.time()
    while time.time() - t0 < a.secs:
        b = time.time()
        runner(x)
        lat.append(time.time() - b)
    el = time.time() - t0
    ms = np.array(lat) * 1000
    print("NPUBENCH " + json.dumps({"zero_copy": zero_copy, "frames": len(lat), "seconds": round(el, 4), "fps": round(len(lat) / el, 4),
                                    "lat_ms_mean": round(float(ms.mean()), 4), "lat_ms_p50": round(float(np.median(ms)), 4), "lat_ms_p95": round(float(np.percentile(ms, 95)), 4),
                                    "lat_ms_p99": round(float(np.percentile(ms, 99)), 4)}), flush=True)


if __name__ == "__main__":
    main()
