"""Masking test of the SHAP explanations (Table faith): binary task, fold 0.

    .venv/bin/python code/faith.py              # LightGBM + float DNN -> results/faith/{lgbm,dnn_float}.json, train_mean.npy
    .venv-finn/bin/python code/faith.py w4      # W4A4 DNN (FINN graph)  -> results/faith/dnn_w4.json

The k features with the largest mean |SHAP| of the model itself (LightGBM: TreeSHAP of the fold-0 board cell on its test
rows; DNN float / W4A4: the seed-42 KernelSHAP runs of shap_float_dnn.py / shap_w4.py) are set to their fold-0 training
mean; k random features (N_RAND draws) are the control. Output drop: mean drop of the true-class probability; macro-F1
drop in points; both on the whole fold-0 test set.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

K, N_RAND = (1, 5, 10), 20
OUT = Path("results/faith")


def masking(proba, X, y, rank, mean, w10) -> dict:
    rng = np.random.default_rng(42)  # the same random draws for every model
    i = np.arange(len(y))
    p0 = proba(X)
    f0, t0 = f1_score(y, p0.argmax(1), average="macro"), p0[i, y]

    def by_class(p):  # where the errors fall: benign rows, attack rows by window length, macro-F1 on the 10-packet rows
        al = p.argmax(1) == 1
        return {"benign_fpr": 100 * float(al[y == 0].mean()), "det_all": 100 * float(al[y == 1].mean()),
                "det_10": 100 * float(al[(y == 1) & w10].mean()), "det_100": 100 * float(al[(y == 1) & ~w10].mean()),
                "f1_10": 100 * float(f1_score(y[w10], p[w10].argmax(1), average="macro")),
                "p_true_benign": float(p[y == 0, 0].mean()), "p_true_attack": float(p[y == 1, 1].mean())}

    def drop(cols):
        Xm = X.astype(np.float64).copy()
        Xm[:, cols] = mean[cols]
        p = proba(Xm.astype(X.dtype))
        return float((t0 - p[i, y]).mean()), float(100 * (f0 - f1_score(y, p.argmax(1), average="macro"))), by_class(p)

    rows = []
    for k in K:
        top = drop(rank[:k])
        draws = [drop(rng.choice(len(mean), k, replace=False)) for _ in range(N_RAND)]
        rnd = np.array([d[:2] for d in draws])
        rows.append({"k": k, "top": [int(j) for j in rank[:k]], "out_top": top[0], "out_rand": float(rnd[:, 0].mean()),
                     "out_rand_sd": float(rnd[:, 0].std()), "f1_top": top[1], "f1_rand": float(rnd[:, 1].mean()),
                     "f1_rand_sd": float(rnd[:, 1].std()), "class_top": top[2],
                     "class_rand": {c: float(np.mean([d[2][c] for d in draws])) for c in top[2]}})
    return {"clean_macro_f1": float(f0), "n_rows": len(y), "class_clean": by_class(p0), "rows": rows}


def kernel_rank(npz: str) -> np.ndarray:
    sv = np.load(npz)["sv"]  # (rows, features, outputs)
    return np.argsort(-np.abs(sv).mean(axis=(0, 2)))


def main_float() -> None:
    sys.path.insert(0, "code")
    import joblib
    import shap
    from libs.data import load_task
    from omegaconf import OmegaConf
    from sklearn.model_selection import StratifiedKFold
    cfg = OmegaConf.load("results/cv/task2/none__lgbm/.hydra/config.yaml")
    X, y, _, feats = load_task(cfg.data.path, 2, cfg.get("drop_window", True))
    tr, te = next(StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed).split(X, y))
    OUT.mkdir(parents=True, exist_ok=True)
    mean = X[tr].astype(np.float64).mean(0)
    np.save(OUT / "train_mean.npy", mean)
    w10 = np.load("results/cv/task2/none__lgbm/oof.npz")["window"][te] <= 10
    np.save(OUT / "w10.npy", w10)
    for model, rank_of in (("lgbm", None), ("dnn", "results/shap_w4/task2_float.npz")):
        d = Path(f"models/board/task2/none__{model}")
        assert json.loads((d / "meta.json").read_text())["raw_features"] == list(feats)
        Xt, yt = np.load(d / "X_test.npy"), np.load(d / "y_test.npy")
        assert np.array_equal(Xt, X[te]) and np.array_equal(yt, y[te])
        pipe = joblib.load(d / "pipeline.joblib")
        if rank_of is None:
            sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(pipe[:-1].transform(Xt))
            sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)
            rank = np.argsort(-np.abs(sv.reshape(len(Xt), len(feats), -1)).mean(axis=(0, 2)))
        else:
            rank = kernel_rank(rank_of)
        res = {"model": model, "ranked": [feats[j] for j in rank], **masking(pipe.predict_proba, Xt, yt, rank, mean, w10)}
        (OUT / f"{'lgbm' if model == 'lgbm' else 'dnn_float'}.json").write_text(json.dumps(res, indent=1))
        print(model, json.dumps(res["rows"]))


def main_w4() -> None:
    sys.path.insert(0, "code")
    from shap_w4 import load_w4
    proba, X, y, meta = load_w4(2)
    rank = kernel_rank("results/shap_w4/task2_w4.npz")
    res = {"model": "dnn_w4", "ranked": [meta["raw_features"][j] for j in rank],
           **masking(proba, X, y, rank, np.load(OUT / "train_mean.npy"), np.load(OUT / "w10.npy"))}
    (OUT / "dnn_w4.json").write_text(json.dumps(res, indent=1))
    print("w4", json.dumps(res["rows"]))


if __name__ == "__main__":
    main_w4() if sys.argv[1:] == ["w4"] else main_float()
