"""Fold-0 deployables for the KV260: per task, the best feature selector of every model.

    .venv/bin/python code/export_board.py            # -> models/board/task{t}/{fs}__{model}/
    .venv/bin/python code/export_board.py --all-fs   # every CV cell, not only the best FS; skips cells already exported

Every cell dir gets
  pipeline.joblib     [signed log1p (nets) +] scaler + FS + classifier, samplers dropped (PS: board/bench_ps.py)
  X_test.npy y_test.npy  raw fold-0 test split, for on-board accuracy
  meta.json
mlp / dnn / cnn cells also get what the DPU / NPU flows quantize and compile:
  preprocess.joblib   signed log1p + scaler + FS, run on the PS in front of the accelerator
  net.pt              float state_dict + arch cfg (libs/nets.py); input (n, 1, 1, d) NCHW for cnn, (n, d) for mlp / dnn
  calib.npy           1000 preprocessed training rows, in that input shape, for post-training quantization
  test_pre.npy        the test split preprocessed, in that input shape
"""
import json
import logging
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from libs.fs import ExactPCA
from libs.models import fit_fold0
from libs.nets import infer
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

log = logging.getLogger(__name__)
SAMPLERS = {"subsample", "smote"}
N_CALIB = 1000
NETS = {"mlp", "dnn", "cnn"}  # float nets the DPU / NPU can run


def pick_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Best macro-F1 feature selector of every model, per task."""
    df = df.sort_values("macro_f1_mean", ascending=False)
    return df.groupby(["task", "model"]).head(1).sort_values(["task", "model"])


def export_cell(row: pd.Series, cv_root: Path, out_root: Path) -> None:
    cfg = OmegaConf.load(cv_root / f"task{row.task}" / f"{row.fs}__{row.model}" / ".hydra" / "config.yaml")
    pipe, X, y, tr, te, classes, feats = fit_fold0(cfg)
    deploy = Pipeline([(n, ExactPCA.of(s) if type(s) is PCA else s) for n, s in pipe.steps if n not in SAMPLERS])
    out = out_root / f"task{row.task}" / f"{row.fs}__{row.model}"
    if out.exists():  # a re-export replaces the whole cell: no stale c/, calib, net.pt from an older feature set
        shutil.rmtree(out)
    out.mkdir(parents=True)
    joblib.dump(deploy, out / "pipeline.joblib")
    np.save(out / "X_test.npy", X[te])
    np.save(out / "y_test.npy", y[te])
    acc = float((deploy.predict(X[te]) == y[te]).mean())
    meta = {"task": int(row.task), "fs": row.fs, "model": row.model, "classes": classes, "raw_features": feats,
            "cv_macro_f1_mean": float(row.macro_f1_mean), "fold0_accuracy": acc}
    if row.model in NETS:
        prep, clf = deploy[:-1], deploy[-1]
        # the accelerators return an argmax index; it is the label only if fold 0 trained on every class
        assert (clf.classes_ == np.arange(len(classes))).all(), clf.classes_
        shape = (1, 1, -1) if row.model == "cnn" else (-1,)
        to_in = lambda a: np.ascontiguousarray(prep.transform(a), np.float32).reshape(len(a), *shape)
        rng = np.random.default_rng(cfg.seed)
        calib, test_pre = to_in(X[rng.choice(tr, min(N_CALIB, len(tr)), replace=False)]), to_in(X[te])
        joblib.dump(prep, out / "preprocess.joblib")
        np.save(out / "calib.npy", calib)
        np.save(out / "test_pre.npy", test_pre)
        net, d = clf.net_, test_pre.shape[-1]
        torch.save({"state_dict": net.state_dict(), "cfg": dict(clf.cfg), "d_in": d, "n_out": len(classes)},
                   out / "net.pt")
        # the float net alone must reproduce the pipeline's predictions (no hidden step lost in the split)
        assert (clf.classes_[infer(net, test_pre).argmax(1)] == deploy.predict(X[te])).all()
        meta["d_in"] = d
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("task %s %s__%s: fold-0 accuracy %.4f -> %s", row.task, row.fs, row.model, acc, out)


def main(cv_root: Path = Path("results/cv"), out_root: Path = Path("models/board"), only: list | None = None,
         all_fs: bool = False) -> None:
    """only: export just these models (python code/export_board.py rf_small et_small)."""
    logging.basicConfig(level=logging.INFO)
    df = pd.read_csv(cv_root / "summary.csv")
    df = df[~df.model.str.endswith("_finn")]  # 4-bit FINN cells are exported by export_finn.py (Brevitas, .venv-finn)
    cells = df.sort_values(["task", "model"]) if all_fs else pick_cells(df)
    if only:
        cells = cells[cells.model.isin(only)]
    if all_fs:
        done = [(out_root / f"task{r.task}" / f"{r.fs}__{r.model}" / "meta.json").exists() for r in cells.itertuples()]
        cells = cells.loc[[not d for d in done]] if len(cells) else cells
    print(cells[["task", "fs", "model", "macro_f1_mean"]].to_string(index=False))
    for _, row in cells.iterrows():
        export_cell(row, cv_root, out_root)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(only=[a for a in args if a != "--all-fs"], all_fs="--all-fs" in args)
