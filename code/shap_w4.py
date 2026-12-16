"""KernelSHAP of the deployed W4A4 DNN (the QONNX file compiled by FINN), evaluated by a NumPy interpreter of its graph.
    .venv-finn/bin/python code/shap_w4.py TASK   -> results/shap_w4/task{t}_w4.npz (+ self-check against verify_output)"""
import json, sys
from pathlib import Path
import joblib, numpy as np, onnx, shap
from onnx import numpy_helper
from shap_float_dnn import N_SAMPLES, sample


def quant(x, scale, zp, bits, signed, narrow):
    lo = (-(2 ** (bits - 1)) + narrow) if signed else 0
    hi = (2 ** (bits - 1) - 1) if signed else (2 ** bits - 1 - narrow)
    return (np.clip(np.round(x / scale + zp), lo, hi) - zp) * scale  # np.round: half to even, as qonnx ROUND




def make_eval(path):
    g = onnx.load(path).graph
    init = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in g.initializer}
    attrs = lambda n: {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
    def run(x):
        env = dict(init); env[g.input[0].name] = x.astype(np.float64)
        for n in g.node:
            i = [env[k] for k in n.input]; a = attrs(n)
            if n.op_type == "Mul": o = i[0] * i[1]
            elif n.op_type == "Quant": o = quant(i[0], i[1], i[2], int(i[3]), a.get("signed", 1), a.get("narrow", 0))
            elif n.op_type == "Transpose": o = np.transpose(i[0], a["perm"])
            elif n.op_type == "MatMul": o = i[0] @ i[1]
            elif n.op_type == "BatchNormalization":
                sc, b, m, v = i[1:5]; o = (i[0] - m) / np.sqrt(v + a.get("epsilon", 1e-5)) * sc + b
            elif n.op_type == "Relu": o = np.maximum(i[0], 0)
            else: raise ValueError(n.op_type)
            env[n.output[0]] = o
        return env[g.output[0].name]
    return run


def load_w4(task: int):
    """(proba on raw rows, X_test, y_test, meta) of the deployed W4A4 DNN, after the reference-output self-check."""
    d = Path(f"models/finn/task{task}_none_dnn_finn"); meta = json.loads((d / "meta.json").read_text())
    run = make_eval(d / "model.onnx")
    ok = np.allclose(run(np.load(d / "verify_input.npy")), np.load(d / "verify_output.npy"), atol=1e-4)
    print("task", task, "evaluator reproduces the deployed reference output:", ok); assert ok
    prep, s = joblib.load(d / "preprocess.joblib"), np.float32(meta["input_scale"])
    def proba(Xraw):
        q = np.clip(np.round(np.asarray(prep.transform(Xraw), np.float32) / s), -128, 127)
        z = run(q); z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
    X, y = np.load(d / "X_test.npy"), np.load(d / "y_test.npy")
    return proba, X, y, meta


def main(task: int, seed: int = 42) -> None:
    proba, X, y, meta = load_w4(task)
    print("fold-0 accuracy of the evaluated model:", float((proba(X).argmax(1) == y).mean()), "(meta:", meta["fold0_brevitas_accuracy"], ")")
    ex, bg = sample(X, seed)
    sv = shap.KernelExplainer(proba, bg).shap_values(X[ex], nsamples=N_SAMPLES, silent=True)
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv  # (rows, features, outputs)
    np.savez(f"results/shap_w4/task{task}_w4" + ("" if seed == 42 else f"_s{seed}") + ".npz", sv=sv, rows=ex, feats=np.array(meta["raw_features"]))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 42)
