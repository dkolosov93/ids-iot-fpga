"""Stratified k-fold CV of one (task, fs, model) cell, optionally repeated (cv.repeats, seeds seed, seed+1, ...).

    python code/run_cv.py task=8 fs=mrmr model=xgb       # -> results/cv/task8/mrmr__xgb/

A cell whose summary.json carries the same cell_hash (config cut to the cell + code + data) is skipped.
"""
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import hydra
import joblib
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from libs.data import load_task
from libs.metrics import evaluate, tpr_at_fpr
from libs.models import build_pipeline, leaky_oversample, scores
from libs.utils import cell_hash, seed_everything, write_env
from omegaconf import DictConfig
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

log = logging.getLogger(__name__)
TWIN_KEYS = ("accuracy", "macro_f1", "balanced_accuracy", "benign_recall")


def splits(cfg: DictConfig, X: np.ndarray, y: np.ndarray, seed: int):
    if not cfg.grouped:
        return StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=seed).split(X, y)
    # identical feature rows share a group, so no test row has an exact copy in its training folds
    groups = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
    log.info("GROUPED run: %d rows in %d distinct feature rows", len(y), len(np.unique(groups)))
    return StratifiedGroupKFold(cfg.cv.folds, shuffle=True, random_state=seed).split(X, y, groups)


def threshold_metrics(cfg: DictConfig, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray,
                      resample: str) -> dict:
    """Binary: TPR at benign FPR 1% / 0.1%. A second pipeline is fitted on the training fold minus a stratified
    validation split; the thresholds come from its validation scores, so no test row picks them."""
    a, v = train_test_split(tr, test_size=cfg.get("threshold_val_frac", 0.1), stratify=y[tr], random_state=cfg.seed)
    pipe = build_pipeline(cfg, resample).fit(X[a], y[a])
    m = tpr_at_fpr(y[v], scores(pipe, X[v])[:, 1], y[te], scores(pipe, X[te])[:, 1])
    log.info("TPR@FPR thresholds from %d benign validation rows (NaN below 10 / fpr)", m["n_val_benign"])
    return m


def run_fold(cfg, X, y, tr, te, classes, n_real, resample) -> tuple[dict, np.ndarray, object]:
    pipe = build_pipeline(cfg, resample)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X[tr], y[tr])
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    t1 = time.perf_counter()
    pred = pipe.predict(X[te])
    t2 = time.perf_counter()
    sc = scores(pipe, X[te])
    m, cm = evaluate(y[te], pred, sc, classes)
    # leaky runs: also score the real test rows only, which separates the synthetic-row effect from the
    # near-balanced test prevalence that oversampling before the split creates
    real = te < n_real
    if cfg.leaky:
        m |= {f"{k}_real": v for k, v in evaluate(y[te][real], pred[real], sc[real], classes)[0].items()}
    clf = pipe[-1]
    if hasattr(clf, "float_twin_"):  # *_finn: the float twin QAT started from, on the same test fold
        st = clf.twin_proba(pipe[:-1].transform(X[te]))
        mt = evaluate(y[te], clf.classes_[st.argmax(1)], st, classes)[0]
        m |= {f"{k}_float_twin": mt[k] for k in TWIN_KEYS}
    if len(classes) == 2 and cfg.get("threshold_val_frac", 0.1) > 0:
        m |= threshold_metrics(cfg, X, y, tr, te, resample)
    m |= {"fit_s": t1 - t0, "predict_s": t2 - t1, "n_test": len(te), "n_test_real": int(real.sum()),
          "conv_warnings": n_conv, **getattr(clf, "best_epoch_", {})}  # nets: early-stopping epoch
    if n_conv:
        log.warning("%d ConvergenceWarning(s), the solver hit max_iter", n_conv)
    return m, cm, pipe


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    out = Path(HydraConfig.get().runtime.output_dir)
    hashes = cell_hash(cfg)
    done = out / "summary.json"
    if (done.exists() and json.loads(done.read_text()).get("cell_hash") == hashes["cell_hash"]
            and (not cfg.save_model or (out / "model_fold0.joblib").exists())):
        log.info("cell up to date (cell_hash %s), skipped", hashes["cell_hash"])
        return
    seed_everything(cfg.seed)
    X, y, classes, _ = load_task(cfg.data.path, cfg.task, cfg.get("drop_window", True))
    write_env(out, cfg.data.path)
    resample = cfg.get("resample", "smote")
    n_real = len(y)
    if cfg.leaky:
        if resample != "smote":
            raise ValueError("the leaky arm moves SMOTE before the split: it needs resample=smote")
        X, y = leaky_oversample(cfg, X, y)
        resample = "none"  # no second, in-fold SMOTE
        log.warning("LEAKY run: SMOTE applied before the split, %d rows", len(y))
    win = pd.read_parquet(cfg.data.path, columns=["Number"])["Number"].to_numpy()  # window length per row, for stratified reporting
    assert len(win) == n_real
    rows, cms, oof = [], [], {}
    for rep in range(cfg.cv.get("repeats", 1)):
        for fold, (tr, te) in enumerate(splits(cfg, X, y, cfg.seed + rep)):
            m, cm, pipe = run_fold(cfg, X, y, tr, te, classes, n_real, resample)
            rows.append({"repeat": rep, "fold": fold, **m})
            cms.append(cm)
            oof[f"r{rep}f{fold}"] = (te, y[te], pipe.predict(X[te]), scores(pipe, X[te]).astype(np.float32))
            log.info("repeat %d fold %d: macro_f1 %.4f acc %.4f (fit %.1fs)", rep, fold, m["macro_f1"],
                     m["accuracy"], m["fit_s"])
            if rep == 0 and fold == 0 and cfg.save_model:
                joblib.dump(pipe, out / "model_fold0.joblib")
                np.save(out / "X_test_fold0.npy", X[te])
                np.save(out / "y_test_fold0.npy", y[te])
    folds = pd.DataFrame(rows)
    folds.to_csv(out / "folds.csv", index=False)
    np.save(out / "confusion.npy", np.stack(cms))
    # per-flow outputs of every test fold (row index, label, prediction, class scores) + window length of all rows
    np.savez_compressed(out / "oof.npz", window=win, **{f"{k}_{n}": v for k, t in oof.items() for n, v in zip(("idx", "y", "pred", "score"), t)})
    stats = folds.drop(columns=["repeat", "fold"])
    summary = {"task": cfg.task, "fs": cfg.fs, "model": cfg.model, "classes": classes, "resample": cfg.get("resample", "smote"),
               "drop_window": cfg.get("drop_window", True), "n_features": X.shape[1], "n_runs": len(folds), **hashes,
               **{f"{k}_mean": v for k, v in stats.mean().items()},
               **{f"{k}_std": v for k, v in stats.std().items()}}
    # written last: its presence (with a matching cell_hash) marks the cell as done
    done.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":  # str hashing is fixed at interpreter start: re-exec with it set
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
    main()
