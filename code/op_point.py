"""Binary models at fixed benign false-positive rates.
Same folds and pipeline as run_cv.py (seed 42, repeat 0); thresholds from a 20% validation split of each training fold
(the 1% target needs >= 1000 benign validation rows), so no test row picks them. Also scored on the 10-packet test rows.
    .venv/bin/python code/op_point.py none__lgbm none__xgb ...   -> results/operating_point/task2_<fs>__<model>.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, "code")
from hydra import compose, initialize_config_dir
from sklearn.model_selection import StratifiedKFold, train_test_split
from libs.data import load_task
from libs.metrics import fpr_threshold
from libs.models import build_pipeline, scores
from libs.utils import seed_everything

T = [0.10, 0.05, 0.02, 0.01]
os.makedirs("results/operating_point", exist_ok=True)
for cell in sys.argv[1:]:
    fs, model = cell.split("__")
    with initialize_config_dir(os.path.abspath("code/conf"), version_base=None):
        cfg = compose("config", overrides=["task=2", f"fs={fs}", f"model={model}"]
                      + ([f"model_params.{model}.max_leaf_nodes=1024"] if model in ("rf_pl", "et_pl") else []))  # as run_pl_cv.sh
    seed_everything(cfg.seed)
    X, y, classes, _ = load_task(cfg.data.path, cfg.task, cfg.get("drop_window", True))
    win = np.load(f"results/cv/task2/{cell}/oof.npz")["window"]
    assert len(win) == len(y) and classes[0] == "Benign"
    rows = []
    for fold, (tr, te) in enumerate(StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed).split(X, y)):
        a, v = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=cfg.seed)
        pipe = build_pipeline(cfg, "smote").fit(X[a], y[a])
        sv, st = scores(pipe, X[v])[:, 1], scores(pipe, X[te])[:, 1]
        yt, w10 = y[te], win[te] <= 10
        r = {"fold": fold, "n_val_benign": int((y[v] == 0).sum()), "n_test_10pkt": int(w10.sum()),
             "benign_in_10pkt": float((yt[w10] == 0).sum() / max(1, (yt == 0).sum()))}
        for name, al0 in [("default", st > 0.5)] + [(f, st > fpr_threshold(sv[y[v] == 0], f)) for f in T]:
            r[f"tpr@{name}"] = float(al0[yt == 1].mean()); r[f"fpr@{name}"] = float(al0[yt == 0].mean())
            r[f"tpr10@{name}"] = float(al0[w10 & (yt == 1)].mean()) if (w10 & (yt == 1)).any() else float("nan")
            r[f"fpr10@{name}"] = float(al0[w10 & (yt == 0)].mean())
        rows.append(r); print(cell, r, flush=True)
    m = {k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))] for k in rows[0] if k != "fold"}
    json.dump({"cell": cell, "classes": list(classes), "n_features": int(X.shape[1]), "folds": rows, "mean_std": m},
              open(f"results/operating_point/task2_{cell}.json", "w"), indent=1)
    print("MEAN", cell, json.dumps({k: round(v[0], 4) for k, v in m.items()}), flush=True)
