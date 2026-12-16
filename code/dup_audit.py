"""Duplicate audit of the processed sample: exact duplicates, label conflicts, and train/test overlap per CV fold.

    PYTHONPATH=code .venv/bin/python code/dup_audit.py  -> results/dup_audit.json
Same folds as run_cv.py (StratifiedKFold, cfg.cv.folds, shuffle, cfg.seed). Overlap is measured before SMOTE,
on the raw feature rows: a test row "leaks" if an identical feature vector sits in that fold's training part.
"""
import json
import logging

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedKFold

from libs.data import load_task

log = logging.getLogger(__name__)


def audit(X: np.ndarray, y: np.ndarray, folds: int, seed: int) -> dict:
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()  # one 64-bit hash per feature row
    hy = pd.util.hash_pandas_object(pd.DataFrame({"h": h, "y": y}), index=False).to_numpy()
    n_lab = pd.Series(y).groupby(h).nunique()
    out = {"rows": len(X), "dup_rows_x": int(len(h) - len(np.unique(h))), "dup_rows_xy": int(len(hy) - len(np.unique(hy))),
           "conflict_vectors": int((n_lab > 1).sum()), "conflict_rows": int(np.isin(h, n_lab.index[n_lab > 1]).sum())}
    leak, leak_cls = [], np.zeros(y.max() + 1)
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        hit = np.isin(h[te], h[tr])
        leak.append(float(hit.mean()))
        np.add.at(leak_cls, y[te][hit], 1)
    out |= {"test_rows_in_train_mean": float(np.mean(leak)), "test_rows_in_train_per_fold": leak,
            "test_rows_in_train_per_class": (leak_cls / np.bincount(y, minlength=len(leak_cls))).round(4).tolist()}
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = OmegaConf.load("code/conf/config.yaml")
    res = {}
    for t in (2, 8, 34):
        X, y, classes, _ = load_task(cfg.data.path, t, cfg.get("drop_window", True))  # the modelled feature space
        res[t] = audit(X, y, cfg.cv.folds, cfg.seed) | {"classes": classes}
        log.info("task %d: %s", t, {k: v for k, v in res[t].items() if not isinstance(v, list)})
    assert res[2]["dup_rows_x"] == res[34]["dup_rows_x"]  # same rows, only the labels differ
    with open("results/dup_audit.json", "w") as f:
        json.dump(res, f, indent=1)
