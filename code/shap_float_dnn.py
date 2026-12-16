"""KernelSHAP of the fold-0 float DNN (no FS), same rows, background and settings as code/shap_w4.py.
    .venv/bin/python code/shap_float_dnn.py TASK   -> results/shap_w4/task{t}_float.npz"""
import json, sys
from pathlib import Path
import joblib, numpy as np, shap


N_EX, N_BG, N_SAMPLES = 500, 100, 1000  # rows fixed (seed 42), seed varies background + sampling


def sample(X, seed):
    ex = np.random.default_rng(42).choice(len(X), N_EX, replace=False)
    bg = X[np.random.default_rng(seed).choice(len(X), N_BG, replace=False)]
    np.random.seed(seed)  # KernelExplainer draws its coalitions from np.random
    return ex, bg


def main(task: int, seed: int = 42) -> None:
    d = Path(f"models/board/task{task}/none__dnn"); f = Path(f"models/finn/task{task}_none_dnn_finn")
    pipe = joblib.load(d / "pipeline.joblib"); X, y = np.load(d / "X_test.npy"), np.load(d / "y_test.npy")
    assert np.array_equal(X, np.load(f / "X_test.npy")), "float and W4A4 cells must share the fold-0 test rows"
    print("task", task, "fold-0 accuracy of the float DNN:", float((pipe.predict(X) == y).mean()))
    ex, bg = sample(X, seed)
    sv = shap.KernelExplainer(pipe.predict_proba, bg).shap_values(X[ex], nsamples=N_SAMPLES, silent=True)
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv
    np.savez(f"results/shap_w4/task{task}_float" + ("" if seed == 42 else f"_s{seed}") + ".npz", sv=sv, rows=ex, feats=np.array(json.loads((d / "meta.json").read_text())["raw_features"]))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 42)
