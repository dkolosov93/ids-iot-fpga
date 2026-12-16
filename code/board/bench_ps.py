"""PS (Cortex-A53) latency and throughput of a fitted pipeline. Runs ON the KV260.

    PYTHONPATH=. python3 board/bench_ps.py CELL/pipeline.joblib CELL/X_test.npy --y CELL/y_test.npy --out ps.json

Needs the same sklearn/imblearn/xgboost/lightgbm/torch versions as the run that saved the joblib
(see that run's env.json); a mismatched sklearn unpickles with a warning and can predict wrongly.
With --out and a classifier, the batch predictions go to OUT with .json -> _pred.i32 (int32), and the JSON gets
macro-F1 and, with $BENIGN (the benign class index), benign recall. --loop with $PACE_HZ: one row per 1/PACE_HZ s.
"""
import argparse
import json
import os
import platform
import time

import joblib
import numpy as np


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """sklearn f1_score(average="macro"): classes present in y or p."""
    f1 = []
    for k in np.union1d(y, p):
        tp, fp, fn = np.sum((p == k) & (y == k)), np.sum((p == k) & (y != k)), np.sum((p != k) & (y == k))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("x")
    ap.add_argument("--y", help="labels, to report on-board accuracy")
    ap.add_argument("--n", type=int, default=1000, help="samples timed one at a time")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out")
    ap.add_argument("--loop", type=float, default=0, help="only predict one sample at a time, as the latency pass, for this many s (power.sh)")
    a = ap.parse_args()

    pipe, X = joblib.load(a.model), np.load(a.x)
    # preprocess.joblib (scaler + FS in front of the DPU / NPU) has no predict: time its transform instead
    classify = hasattr(pipe, "predict")
    run = pipe.predict if classify else pipe.transform
    # one sample at a time: n_jobs=1, else sklearn forests start a thread pool on every call (~110 ms on the A53,
    # whatever the model). The batch pass below keeps the model's own n_jobs.
    steps = [s for _, s in pipe.steps] if hasattr(pipe, "steps") else [pipe]
    jobs = {s: s.n_jobs for s in steps if getattr(s, "n_jobs", None) not in (None, 1)}
    for s in jobs:
        s.n_jobs = 1
    for x in X[: a.warmup]:
        run(x[None])
    if a.loop:  # power.sh: the timed one-sample step looped; pwr.sh samples only while $PWR_MARK exists
        mark = os.environ.get("PWR_MARK")
        if mark:
            open(mark, "w").close()
        per = 1 / float(os.environ["PACE_HZ"]) if float(os.environ.get("PACE_HZ", 0)) > 0 else 0
        t0 = time.perf_counter()
        k = 0
        while time.perf_counter() - t0 < a.loop:
            run(X[k % len(X)][None])
            k += 1
            if per:  # absolute deadlines; behind schedule = flat out, loop_rows / loop_s is the achieved rate
                time.sleep(max(0.0, t0 + k * per - time.perf_counter()))
        t = time.perf_counter() - t0
        if mark:
            os.remove(mark)
        print(json.dumps({"loop_rows": k, "loop_s": round(t, 3)}))
        return
    lat = []
    for x in X[: a.n]:
        t = time.perf_counter()
        run(x[None])
        lat.append((time.perf_counter() - t) * 1e3)
    for s, j in jobs.items():
        s.n_jobs = j
    t = time.perf_counter()
    pred = run(X)
    batch_s = time.perf_counter() - t
    tm = []
    for _ in range(1001):  # timer overhead: one back-to-back perf_counter() pair (inside every latency sample)
        t = time.perf_counter()
        tm.append((time.perf_counter() - t) * 1e3)
    res = {"model": a.model, "machine": platform.machine(), "n_latency": len(lat),
           "latency_ms_mean": float(np.mean(lat)), "latency_ms_p50": float(np.percentile(lat, 50)),
           "latency_ms_p95": float(np.percentile(lat, 95)), "latency_ms_p99": float(np.percentile(lat, 99)),
           "timer_ms": float(np.median(tm)),
           "batch_n": len(X), "throughput_sps": len(X) / batch_s,
           "latency_n_jobs_forced_1": [type(s).__name__ for s in jobs]}
    if a.y and classify:
        y = np.load(a.y)
        res["accuracy"] = float((pred == y).mean())
        res["macro_f1"] = macro_f1(y, pred)
        b = int(os.environ.get("BENIGN", -1))
        if b >= 0 and (y == b).any():
            res["benign_recall"] = float((pred[y == b] == b).mean())
    if classify and a.out:
        np.asarray(pred).astype("<i4").tofile(a.out.replace(".json", "_pred.i32"))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
