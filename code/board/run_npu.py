"""RUNS ON THE KV260 (zu_npu_ip_1104 overlay). On-board accuracy and batch-1 latency of a cnn snapshot over the
preprocessed test split, through the runner's float input path (quantize + layout on the ARM, as a deployed
IDS would feed it). Raw NPU throughput with zero-copy input comes from npu_bench.py (see bench.sh).

    source /etc/vai.sh ""; export NPU_XCLBIN_PATH=... NPU_IP=ZU_NPU_IP_1104
    python3 run_npu.py SNAPSHOT_DIR test_pre.npy y_test.npy --out npu.json
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "/usr/bin")  # vart_ml_runner.py ships there; reuse its input-format conversion
import numpy as np
import VART
import vart_ml_runner as R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("x", help="preprocessed float rows, (n, 1, 1, d)")
    ap.add_argument("y")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runner = VART.Runner(snapshot_dir=a.snapshot, input_format="from_snapshot", npu_only=False)
    shape, typ, fmt = runner.input_shapes[0], runner.input_types[0], runner.input_shape_formats[0]
    X, y = np.load(a.x), np.load(a.y)
    X = X.reshape(len(X), -1)
    pad = int(np.prod(shape)) - X.shape[1]  # deploy_npu.py adds a zero input column to some nets (vaisw CHANNEL_PAD)
    assert pad in (0, 1), f"snapshot wants {int(np.prod(shape))} inputs, rows have {X.shape[1]}"
    X = np.pad(X, ((0, 0), (0, pad)))
    feed = lambda x: [R.transform_input_data(x.reshape(shape).astype(typ), "from_snapshot", fmt)]

    n_out = np.asarray(runner(feed(X[0]))[0]).size
    assert n_out == len(np.unique(y)), f"NPU output has {n_out} values for {len(np.unique(y))} classes (padded?)"
    for _ in range(a.warmup):
        runner(feed(X[0]))
    pred, ms = np.empty(len(X), np.int64), []
    for i in range(len(X)):
        t0 = time.perf_counter()
        pred[i] = np.asarray(runner(feed(X[i]))[0]).argmax()
        ms.append((time.perf_counter() - t0) * 1e3)
    res = {"device": "npu", "n": len(X), "accuracy": float((pred == y).mean()), "e2e_ms_mean": float(np.mean(ms)),
           "e2e_ms_p50": float(np.percentile(ms, 50)), "e2e_ms_p99": float(np.percentile(ms, 99))}
    np.save(a.out.replace(".json", "_pred.npy"), pred)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
