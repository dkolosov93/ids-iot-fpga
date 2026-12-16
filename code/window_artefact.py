"""The window-size artefact on the run_cv fold splits.

    THREADS=16 PYTHONPATH=code .venv/bin/python code/window_artefact.py      # -> results/window_artefact/*.csv

Number is the extractor's packets per window (10 or 100); window = Number >= 50.
  one_rule.csv        2 classes: 'Number >= 50 -> Attack'; 8 classes: OneR (majority training class per window size)
  window_predict.csv  in-fold LightGBM predicting the window size from the 36 remaining features (AUC, accuracy)
  stratified.csv      main-protocol LightGBM (36 and 39 features) scored per window size on each test fold
  window_by_label.csv rows per 34-class label and window size
"""
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from omegaconf import OmegaConf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from libs.data import WINDOW_COLS, load_task
from libs.metrics import benign_index
from libs.models import build_pipeline
from libs.utils import seed_everything

log = logging.getLogger(__name__)
OUT = Path("results/window_artefact")
THREADS = int(os.environ.get("THREADS", 8))
WINDOW_AT = 50  # between the two window lengths, 10 and 100


def scores_of(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    """Metrics that stay defined when a stratum lacks some classes (macro-F1 over the classes present in y)."""
    b = benign_index(classes)
    ben = y == b
    return {"n": len(y), "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0),
            "benign_fpr": (pred[ben] != b).mean() if ben.any() else np.nan}


def folds(cfg, X, y):
    return StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed).split(X, y)


def one_rule(cfg, task: int, win: np.ndarray) -> list[dict]:
    X, y, classes, _ = load_task(cfg.data.path, task, drop_window=False)
    rows = []
    for fold, (tr, te) in enumerate(folds(cfg, X, y)):
        if task == 2:
            pred = win[te].astype(np.int64)  # Attack = 1
        else:  # OneR: each window size predicts its majority training class
            maj = {w: np.bincount(y[tr][win[tr] == w]).argmax() for w in (False, True)}
            pred = np.where(win[te], maj[True], maj[False])
        rows.append({"task": task, "fold": fold, **scores_of(y[te], pred, classes)})
    return rows


def window_predict(cfg, X36: np.ndarray, y: np.ndarray, win: np.ndarray) -> list[dict]:
    params = {**OmegaConf.to_container(cfg.model_params.lgbm, resolve=True), "n_jobs": THREADS}
    rows = []
    for fold, (tr, te) in enumerate(folds(cfg, X36, y)):  # the binary task's splits
        p = LGBMClassifier(**params).fit(X36[tr], win[tr]).predict_proba(X36[te])[:, 1]
        rows.append({"fold": fold, "auc": roc_auc_score(win[te], p), "accuracy": accuracy_score(win[te], p >= 0.5),
                     "share_window100": win[te].mean()})
    return rows


def stratified(cfg, task: int, win: np.ndarray) -> list[dict]:
    rows = []
    for drop in (True, False):
        c = cfg.copy()
        c.task, c.fs, c.model, c.drop_window = task, "none", "lgbm", drop
        c.model_params.lgbm.n_jobs = THREADS
        X, y, classes, _ = load_task(cfg.data.path, task, drop_window=drop)
        for fold, (tr, te) in enumerate(folds(cfg, X, y)):
            pred = build_pipeline(c).fit(X[tr], y[tr]).predict(X[te])
            for name, s in (("window10", ~win[te]), ("window100", win[te]), ("all", np.ones(len(te), bool))):
                rows.append({"task": task, "n_features": X.shape[1], "fold": fold, "stratum": name,
                             **scores_of(y[te][s], pred[s], classes)})
        log.info("task %d, %d features: done", task, X.shape[1])
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = OmegaConf.load(Path(__file__).parent / "conf" / "config.yaml")
    OmegaConf.set_struct(cfg, False)
    seed_everything(cfg.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    X39, y2, _, feats = load_task(cfg.data.path, 2, drop_window=False)
    win = X39[:, feats.index("Number")] >= WINDOW_AT
    keep = [i for i, f in enumerate(feats) if f not in WINDOW_COLS]
    labels = pd.read_parquet(cfg.data.path, columns=["label"])["label"]
    pd.crosstab(labels, np.where(win, "window100", "window10")).to_csv(OUT / "window_by_label.csv")
    pd.DataFrame(one_rule(cfg, 2, win) + one_rule(cfg, 8, win)).to_csv(OUT / "one_rule.csv", index=False)
    pd.DataFrame(window_predict(cfg, X39[:, keep], y2, win)).to_csv(OUT / "window_predict.csv", index=False)
    pd.DataFrame([r for t in (2, 8, 34) for r in stratified(cfg, t, win)]).to_csv(OUT / "stratified.csv", index=False)
    for f in ("one_rule", "window_predict", "stratified"):
        d = pd.read_csv(OUT / f"{f}.csv").drop(columns="fold")
        keys = [k for k in ("task", "n_features", "stratum") if k in d]
        print(f, (d.groupby(keys).mean() if keys else d.mean()).round(4).to_string(), sep="\n")


if __name__ == "__main__":
    main()
