"""Counterfactual window test on the 39-feature binary LightGBM (no FS, folds 0-2, as the evasion test): does the
binary decision rest on the window length (Number), which the attacker cannot set? On each test fold, Number is
switched between 10 and 100 and Tot sum = AVG x Number is recomputed (the identity of evasion_space.derive); nothing
else changes. Also the share of the mean |SHAP| on Number and on the 11 features the evasion attacker may change.

    PYTHONPATH=code .venv/bin/python code/number_flip.py     # after the 39-feature grid and explain.py on it
    -> results/shap_39/number_flip.json
"""
import csv
import json

import numpy as np
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedKFold

from libs.data import load_task
from libs.models import build_pipeline
from libs.utils import seed_everything

CV, SHAP = "results/cv_39", "results/shap_39"
CH = {"Header_Length", "Time_To_Live", "Min", "Max", "AVG", "Std", "IAT", "Tot size", "Tot sum", "Variance", "Rate"}


def flip(a: np.ndarray, n: int, c: dict) -> np.ndarray:
    a = a.copy()
    a[:, c["Number"]] = n
    a[:, c["Tot sum"]] = a[:, c["AVG"]] * n
    return a


def main() -> None:
    share = {}
    for t in (2, 8, 34):
        v = {r[""]: float(r["0"]) for r in csv.DictReader(open(f"{SHAP}/task{t}/mean_abs_shap.csv"))}
        tot = sum(v.values())
        share[t] = {"changeable": 100 * sum(x for f, x in v.items() if f in CH) / tot, "Number": 100 * v["Number"] / tot}
    cfg = OmegaConf.load(f"{CV}/task2/none__lgbm/.hydra/config.yaml")
    X, y, _, feats = load_task(cfg.data.path, cfg.task, cfg.get("drop_window", True))
    c = {f: i for i, f in enumerate(feats)}
    rows = []
    for k, (tr, te) in enumerate(StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed).split(X, y)):
        if k >= 3:
            break
        seed_everything(cfg.seed)
        pipe = build_pipeline(cfg).fit(X[tr], y[tr])
        xt, yt = X[te], y[te]
        num = xt[:, c["Number"]]
        a100, a10, b = (yt == 1) & (num == 100), (yt == 1) & (num == 10), yt == 0
        r = {"fold": k, "n_attack_100": int(a100.sum()), "n_attack_10": int(a10.sum()), "n_benign": int(b.sum()),
             "det_attack_100": float(pipe.predict(xt[a100]).mean()),
             "det_attack_100_flipped_to_10": float(pipe.predict(flip(xt[a100], 10, c)).mean()),
             "det_attack_10": float(pipe.predict(xt[a10]).mean()),
             "det_attack_10_flipped_to_100": float(pipe.predict(flip(xt[a10], 100, c)).mean()),
             "fpr_benign": float(pipe.predict(xt[b]).mean()),
             "fpr_benign_flipped_to_100": float(pipe.predict(flip(xt[b], 100, c)).mean())}
        rows.append(r)
        print(r, flush=True)
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k.startswith(("det", "fpr"))}
    with open(f"{SHAP}/number_flip.json", "w") as fh:
        json.dump({"shap_share": share, "folds": rows, "mean": m}, fh, indent=1)
    print("SHARE", json.dumps(share))
    print("MEAN", json.dumps(m))


if __name__ == "__main__":
    main()
