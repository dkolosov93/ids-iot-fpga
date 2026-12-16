"""RUNS ON THE KV260 (DPU overlay). On-board accuracy and batch-1 latency of a compiled cnn xmodel over the
preprocessed test split. The scaler + FS in front of it run on the PS and are timed by bench_ps.py on
preprocess.joblib; raw DPU throughput comes from `xdputil benchmark` (see bench.sh).

    python3 run_dpu.py cnn.xmodel test_pre.npy y_test.npy --out dpu.json
"""
import argparse
import json
import time

import numpy as np
import vart
import xir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("xmodel")
    ap.add_argument("x", help="preprocessed float rows, (n, 1, 1, d)")
    ap.add_argument("y")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    subs = [s for s in xir.Graph.deserialize(a.xmodel).get_root_subgraph().toposort_child_subgraph()
            if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
    assert len(subs) == 1, f"expected 1 DPU subgraph, got {len(subs)}"
    r = vart.Runner.create_runner(subs[0], "run")
    it, ot = r.get_input_tensors()[0], r.get_output_tensors()[0]
    ib, ob = [np.zeros(tuple(it.dims), np.int8)], [np.zeros(tuple(ot.dims), np.int8)]
    scale = 2.0 ** it.get_attr("fix_point")
    X, y = np.load(a.x), np.load(a.y)
    X = X.reshape((len(X),) + tuple(it.dims)[1:])  # NCHW (n,1,1,d) -> NHWC (n,1,d,1): same order, C = 1

    for _ in range(a.warmup):
        r.wait(r.execute_async(ib, ob))
    pred, run_ms, e2e_ms = np.empty(len(X), np.int64), [], []
    for i in range(len(X)):
        t0 = time.perf_counter()
        ib[0][0] = np.clip(np.round(X[i] * scale), -128, 127)
        t1 = time.perf_counter()
        r.wait(r.execute_async(ib, ob))
        t2 = time.perf_counter()
        pred[i] = ob[0].argmax()  # int8 logits share one positive scale, so the argmax is the class
        e2e_ms.append((time.perf_counter() - t0) * 1e3)
        run_ms.append((t2 - t1) * 1e3)
    res = {"device": "dpu", "n": len(X), "accuracy": float((pred == y).mean()),
           # same rows as deploy_dpu.py's CPU int8 simulation (quant.json): a gap means the compiled layout differs
           "accuracy_first_2000": float((pred[:2000] == y[:2000]).mean()),
           "dpu_ms_mean": float(np.mean(run_ms)), "dpu_ms_p50": float(np.percentile(run_ms, 50)),
           "dpu_ms_p99": float(np.percentile(run_ms, 99)),
           "e2e_ms_mean": float(np.mean(e2e_ms)), "e2e_ms_p99": float(np.percentile(e2e_ms, 99))}
    np.save(a.out.replace(".json", "_pred.npy"), pred)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
