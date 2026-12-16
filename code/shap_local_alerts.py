"""Per-alert TreeSHAP explanations of the binary LightGBM (fold 0, no FS) for three test flows: a detected attack, a
false alert and a missed attack. Same refit as code/explain.py tree_shap; the flow of each case is the one with the
median model output of its group, so the examples are typical ones and not hand-picked.

    python code/shap_local_alerts.py      (from the repository root)
      -> results/shap_local/{fig_shap_local.png, local_alerts.json}

Needs results/cv/task2/none__lgbm/ (run_grid.sh) and results/shap/task2/beeswarm_fold0.npz (explain.py), which it
checks the refit against.
"""
import json, sys
from pathlib import Path
from collections import Counter
import numpy as np, shap
sys.path.insert(0, "code"); sys.path.insert(0, "code/paper")
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedKFold
from libs.data import load_task
from libs.models import build_pipeline
from libs.utils import seed_everything
from make_figs import _plt, OI, CM
cfg = OmegaConf.load("results/cv/task2/none__lgbm/.hydra/config.yaml")
X, y, classes, feats = load_task(cfg.data.path, cfg.task, cfg.get("drop_window", True))
_, y34, names34, _ = load_task(cfg.data.path, 34, cfg.get("drop_window", True))
tr, te = next(iter(StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed).split(X, y)))
seed_everything(cfg.seed)
pipe = build_pipeline(cfg).fit(X[tr], y[tr])
ex = shap.TreeExplainer(pipe.named_steps["clf"])
sv = np.asarray(ex.shap_values(pipe[:-1].transform(X[te])))
sv = sv[1] if sv.ndim == 3 and sv.shape[0] == 2 else sv.reshape(len(te), -1)
base = float(np.asarray(ex.expected_value).reshape(-1)[-1])
old = np.load("results/shap/task2/beeswarm_fold0.npz")["values"][:, :, 0]
print("max |diff| to the stored fold-0 SHAP values:", float(np.abs(sv - old).max()))
out = base + sv.sum(1); pred = pipe.predict(X[te]); yt = y[te]; lab = np.array(names34)[y34[te]]
print("pred == (output > 0):", float(((out > 0) == (pred == 1)).mean()))
def median_row(mask):
    idx = np.flatnonzero(mask); return int(idx[np.argsort(out[idx])[len(idx) // 2]])
missed = (yt == 1) & (pred == 0)
top_missed = Counter(lab[missed]).most_common(3); print("missed attacks by type:", top_missed, int(missed.sum()))
cases = [("(a) {}, detected", (lab == "DDoS-ICMP_Flood") & (pred == 1)),
         ("(b) {}, raised as attack", (yt == 0) & (pred == 1)),
         ("(c) {}, missed", missed & (lab == top_missed[0][0]))]
plt = _plt(); fig, axs = plt.subplots(1, 3, figsize=(18.0 * CM, 5.8 * CM), layout="constrained")
res = []
for ax, (title, mask) in zip(axs, cases):
    i = median_row(mask); s = sv[i]; top = np.argsort(-np.abs(s))[:6]
    vals = [float(s[j]) for j in top] + [float(s.sum() - s[top].sum())]
    names = [f"{feats[j]} = {X[te][i, j]:.4g}" for j in top] + [f"other {len(feats) - 6} features"]
    ax.barh(range(7)[::-1], vals, height=0.7, color=[OI["verm"] if v > 0 else OI["blue"] for v in vals])
    ax.set_yticks(range(7)[::-1], names); ax.tick_params(axis="y", length=0); ax.grid(False, axis="y")
    ax.axvline(0, color="#404040", lw=0.6); fig.text((2 * list(axs).index(ax) + 1) / 6, 0.985, title.format(lab[i]), ha="center", va="top", fontsize=8, fontweight="bold")
    ax.set_xlabel(f"log-odds {out[i]:+.1f}")
    res.append({"case": title.format(lab[i]), "type": str(lab[i]), "n_group": int(mask.sum()), "output": float(out[i]), "base": base,
                "p_attack": float(1 / (1 + np.exp(-out[i]))), "top": dict(zip(names, vals))})
fig.suptitle(" ", fontsize=8)
fig.supxlabel("SHAP value (contribution to the attack output; right: towards attack, left: towards benign)", fontsize=8)
Path("results/shap_local").mkdir(parents=True, exist_ok=True)
fig.savefig("results/shap_local/fig_shap_local.png"); json.dump(res, open("results/shap_local/local_alerts.json", "w"), indent=1)
print(json.dumps(res))
