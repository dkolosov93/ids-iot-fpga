"""SHAP per task.

    PYTHONPATH=code .venv/bin/python code/explain.py      # -> results/shap/task{2,8,34}/
    PYTHONPATH=code .venv/bin/python code/explain.py results/cv_39 results/shap_39   # the 39-feature models

The FS-none LightGBM cell of each task (else the best cell by explain.metric) is refit on every CV fold. LightGBM gets
exact TreeSHAP (shap.TreeExplainer) on its whole test fold: the scaler is per-feature affine, so attributions map 1:1 to
the raw features. Shares are class-balanced (mean |SHAP| per true class, then the mean over classes), so rare classes
count as much as DDoS; per fold, then mean, sd and a t 95% CI over folds.
Outputs: shap_shares.csv (class, feature, share mean / sd / CI; class 'all' = class-balanced), shap_shares_folds.csv
(per fold), mean_abs_shap.csv (the old format: feature, mean |SHAP|), model.json, bar_global.png, beeswarm_<class>.png
(fold 0). Other cells (no FS-none LightGBM in the grid, e.g. the smoke test) keep the old fold-0 PermutationExplainer.
"""
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from libs.data import load_task
from libs.models import build_pipeline, fit_fold0, scores
from libs.utils import seed_everything
from omegaconf import OmegaConf
from scipy import stats
from sklearn.model_selection import StratifiedKFold

log = logging.getLogger(__name__)


def tree_shap(cfg, folds: int | None = None) -> tuple:
    """Exact TreeSHAP of the refit LightGBM on each test fold. Returns (per-fold |SHAP| per class, classes, feats,
    fold-0 Explanation per class)."""
    X, y, classes, feats = load_task(cfg.data.path, cfg.task, cfg.get("drop_window", True))
    per_fold, expl = [], None
    for k, (tr, te) in enumerate(StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed).split(X, y)):
        if folds is not None and k >= folds:
            break
        seed_everything(cfg.seed)
        pipe = build_pipeline(cfg).fit(X[tr], y[tr])
        Z = pipe[:-1].transform(X[te])  # scaler (+ passthrough FS); samplers are skipped at transform
        ex = shap.TreeExplainer(pipe.named_steps["clf"])
        sv = ex.shap_values(Z)
        sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)
        sv = sv[..., None] if sv.ndim == 2 else sv  # binary LightGBM: one log-odds output
        a = np.abs(sv).mean(-1)  # (rows, features), over outputs
        per_fold.append(np.stack([a[y[te] == c].mean(0) for c in range(len(classes))]))  # every class is in each fold
        if k == 0:
            base = np.broadcast_to(np.asarray(ex.expected_value).reshape(-1), (sv.shape[-1],))
            expl = [shap.Explanation(sv[:, :, j], base_values=np.full(len(te), base[j]), data=X[te],
                                     feature_names=feats) for j in range(sv.shape[-1])]
        log.info("task %s fold %d: TreeSHAP on %d rows", cfg.task, k, len(te))
    return np.stack(per_fold), classes, feats, expl


def shares(per_fold: np.ndarray, classes: list, feats: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """per_fold: (folds, classes, features) mean |SHAP|. Shares per class and class-balanced ('all')."""
    rows = []
    for k, pf in enumerate(per_fold):
        for c, v in [("all", pf.mean(0)), *zip(classes, pf)]:
            rows += [{"fold": k, "class": c, "feature": f, "mean_abs": float(m), "share": float(m / v.sum())}
                     for f, m in zip(feats, v)]
    folds = pd.DataFrame(rows)
    g = folds.groupby(["class", "feature"], sort=False)["share"]
    summ = g.agg(share_mean="mean", share_sd="std", n_folds="count").reset_index()
    half = stats.t.ppf(0.975, summ.n_folds - 1) * summ.share_sd / np.sqrt(summ.n_folds)
    summ["ci95_lo"], summ["ci95_hi"] = summ.share_mean - half, summ.share_mean + half
    return folds, summ


def explain_task(row: pd.Series, cv_root: Path, out_root: Path) -> None:
    cfg = OmegaConf.load(cv_root / f"task{row.task}" / f"{row.fs}__{row.model}" / ".hydra" / "config.yaml")
    out = out_root / f"task{row.task}"
    out.mkdir(parents=True, exist_ok=True)
    if row.fs == "none" and row.model == "lgbm":
        per_fold, classes, feats, sv = tree_shap(cfg)
        # fold-0 values + feature values for the paper's compact beeswarm grid (make_figs.shap_beeswarm_grid)
        np.savez_compressed(out / "beeswarm_fold0.npz", values=np.stack([e.values for e in sv], -1),
                            data=np.asarray(sv[0].data), feats=np.array(feats), classes=np.array(classes))
        folds, summ = shares(per_fold, classes, feats)
        folds.to_csv(out / "shap_shares_folds.csv", index=False)
        summ.to_csv(out / "shap_shares.csv", index=False)
        imp = pd.Series(per_fold.mean(1).mean(0), feats).sort_values()
    else:
        pipe, X, _, tr, te, classes, feats = fit_fold0(cfg)
        rng = np.random.default_rng(cfg.seed)
        bg = X[rng.choice(tr, cfg.explain.n_background, replace=False)]
        xs = X[rng.choice(te, min(cfg.explain.n_explain, len(te)), replace=False)]
        e = shap.PermutationExplainer(lambda a: scores(pipe, a), bg, feature_names=feats, seed=cfg.seed)(xs)
        np.save(out / "shap_values.npy", e.values)
        sv = [e[:, :, c] for c in range(len(classes))]
        imp = pd.Series(np.abs(e.values).mean(axis=(0, 2)), feats).sort_values()
    (out / "model.json").write_text(json.dumps({"fs": row.fs, "model": row.model, "classes": classes}))
    imp.to_csv(out / "mean_abs_shap.csv")
    imp.tail(20).plot.barh(figsize=(6, 6), xlabel="mean |SHAP| (class-balanced)")
    plt.tight_layout()
    plt.savefig(out / "bar_global.png", dpi=200)
    plt.close()
    # binary: only the Attack output (TreeSHAP binary LightGBM has just that one); multi-class: one beeswarm per class
    for j, c in ([(len(sv) - 1, 1)] if len(classes) == 2 else enumerate(range(len(classes)))):
        shap.plots.beeswarm(sv[j], max_display=15, show=False)
        plt.title(classes[c])
        plt.savefig(out / f"beeswarm_{classes[c]}.png", dpi=200, bbox_inches="tight")
        plt.close()
    log.info("task %s: explained %s + %s", row.task, row.fs, row.model)


def main(cv_root: Path = Path("results/cv"), out_root: Path = Path("results/shap")) -> None:
    logging.basicConfig(level=logging.INFO)
    metric = OmegaConf.load(Path(__file__).parent / "conf" / "config.yaml").explain.metric
    df = pd.read_csv(cv_root / "summary.csv")
    df = df[~df.model.str.endswith(("_pl", "_hw"))]  # explain the CPU models; hardware-sized twins are deployment variants
    for task, g in df.groupby("task"):
        lgbm = g[(g.fs == "none") & (g.model == "lgbm")]
        explain_task(lgbm.iloc[0] if len(lgbm) else g.loc[g[f"{metric}_mean"].idxmax()], cv_root, out_root)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
