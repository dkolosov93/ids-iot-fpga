"""Feature-space evasion test v2.

    PYTHONPATH=code .venv/bin/python code/evasion.py 2 [0,1,2]   # task 2 | 8, CV folds -> results/evasion/task<t>*.csv

Threat model. The attacker changes only size / timing primitives of its own attack flows (PRIMITIVES); Number (the
extraction window) and the flag / protocol features stay fixed. Derived features follow their sources (Tot size = AVG,
Tot sum = AVG x Number, Variance = Std^2, Rate keeps the row's Rate x IAT product), and Min <= AVG <= Max,
Std <= Max - Min hold after every step (project(), evasion_space.py). Budget per row and primitive (and Rate): an L-inf
ball of radius eps in u = (signed log1p(x) - mean) / sd (the deployed MLP pipeline's fitted scaler), i.e.
x' in [(1+x)e^(-eps sd) - 1, (1+x)e^(eps sd) - 1], cut to the training-data range (extended to the row's own value); eps = inf is the training range only (sanity check).
evasion_budget.py reports what that means in ms / bytes.

Attacks, on the deployed fold-0 cells (fold > 0: same configs refit, cached in models/evasion/): random point in the
ball, mimicry (primitives of a benign training flow, eps = inf), white-box PGD on the nets (STEPS steps, RESTARTS
restarts, CE and CW-margin losses), the MLP's PGD rows transferred to the trees, and on the trees a score-based random
search and a decision-based boundary attack (evasion_trees.py). Per row the strongest candidate over restarts, losses
and every eps' <= eps is kept (lowest margin of the attacked pipeline), so scores never rise with eps.
Rows: up to N_PER_FAMILY test attack flows per family. Output per (fold, model, attack, eps, family): detection rate,
share labelled Benign, accuracy in the task's labels; family 'all' is weighted by the test fold's family mix; benign_fpr
is the clean benign false-positive rate (argmax operating point); violations = share of rows breaking an identity.
"""
import copy
import csv
import json
import os
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
from evasion_space import box, derive, dist, finalize, independent, make_space, project, u_of, violations
from evasion_trees import HSJ_STARTS, boundary_attack, margin, random_search
from libs.data import GROUPS_8, load_task
from libs.models import build_pipeline
from libs.nets import DEVICE
from libs.utils import seed_everything
from omegaconf import OmegaConf
from libs.metrics import fpr_threshold
from libs.models import scores
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.nn import functional as F

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
FAMILIES = [f for f in GROUPS_8 if f != "Benign"]
EPS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, np.inf]
NETS, TREES = ["mlp", "dnn", "cnn"], ["lgbm", "xgb", "rf_pl"]  # rf_pl: the one size-limited forest
N_PER_FAMILY, STEPS, RESTARTS, N_MIMIC, SEED = 2000, 100, 5, 5, 42
# EVASION_VAL=0.01 -> binary only, the operating-point refits of op_point.py (80/20 split of the training fold,
# seed 42) attacked, alerts at the threshold giving that benign FPR on the 20% validation rows
VAL = float(os.environ.get("EVASION_VAL", 0))


# ---------------------------------------------------------------- data and models
def meta(task: int, model: str) -> dict:
    return json.loads((ROOT / "models/board" / f"task{task}" / f"none__{model}" / "meta.json").read_text())


def cv_cfg(task: int, model: str):
    return OmegaConf.load(ROOT / "results/cv" / f"task{task}" / f"none__{model}" / ".hydra" / "config.yaml")


def context(task: int, fold: int) -> SimpleNamespace:
    """Fold `fold` of run_cv's split, the attacked test rows, and the feasible space: budget units from the deployed
    MLP pipeline's fitted scaler (signed log1p -> StandardScaler, the units the nets see), raw range from the
    training part."""
    names = meta(task, "mlp")["raw_features"]  # the cells' feature list (36 once the window columns are dropped)
    cfg = cv_cfg(task, "mlp")
    path, dw = str(ROOT / cfg.data.path), cfg.get("drop_window", True)
    X, y, classes, feats = load_task(path, task, dw)
    X = X[:, [feats.index(n) for n in names]]
    y8, cls8 = (y, classes) if task == 8 else load_task(path, 8, dw)[1:3]
    tr, te = list(StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed).split(X, y))[fold]
    val = None
    if VAL:
        assert task == 2, "the validation threshold is binary only"
        tr, val = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=cfg.seed)  # as op_point.py
    win = np.load(ROOT / "results/cv" / f"task{task}" / "none__mlp" / "oof.npz")["window"]  # packets per window
    assert len(win) == len(y)
    w10_te = win[te] <= 10
    benign = next(i for i, n in enumerate(classes) if n.startswith("Benign"))  # 34 classes: BenignTraffic
    Xtr = X[tr].astype(np.float64)
    sc = load_pipe(task, "mlp", SimpleNamespace(fold=fold, names=names, classes=classes, Xtr=X[tr], ytr=y[tr],
                                                Xte=X[te])).named_steps["scale"]
    sp = make_space(names, sc.mean_.astype(np.float64), sc.scale_.astype(np.float64), Xtr.min(0), Xtr.max(0))
    rng = np.random.default_rng([SEED, fold])
    fam_te = np.asarray(cls8)[y8[te]]
    rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(fam_te == f), min(N_PER_FAMILY, int((fam_te == f).sum())),
                                              replace=False) for f in FAMILIES if (fam_te == f).any()]))
    pool = np.concatenate([rng.choice(np.flatnonzero(y[tr] == k), min(500, int((y[tr] == k).sum())), replace=False)
                           for k in range(len(classes))])  # class-balanced start flows for the boundary attack
    x0 = X[te][rows].astype(np.float64)
    return SimpleNamespace(task=task, fold=fold, names=names, classes=classes, benign=benign, sp=sp, rng=rng, thr=None,
                           Xval=None if val is None else X[val], yval=None if val is None else y[val],
                           idx=te[rows], w10=w10_te[rows],
                           weight10={f: int(((fam_te == f) & w10_te).sum()) for f in FAMILIES},
                           Xtr=X[tr], ytr=y[tr], Xte=X[te], yte=y[te], x0=x0, x0f=X[te][rows], ya=y[te][rows],
                           fam=fam_te[rows], weight={f: int((fam_te == f).sum()) for f in FAMILIES},
                           benign_tr=Xtr[y[tr] == benign], pool=Xtr[pool])


def load_pipe(task: int, model: str, c: SimpleNamespace):
    """Fold 0: the deployed board cell (checked against the split); other folds: the same config refit, cached."""
    if c.fold == 0 and not VAL:
        cell = ROOT / "models/board" / f"task{task}" / f"none__{model}"
        assert meta(task, model)["raw_features"] == c.names, f"{model}: feature list differs"
        assert np.array_equal(np.load(cell / "X_test.npy"), c.Xte), f"{model}: fold 0 differs from the board cell"
        pipe = joblib.load(cell / "pipeline.joblib")
    else:
        path = ROOT / ("models/evasion_val" if VAL else "models/evasion") / f"task{task}" / f"fold{c.fold}" / f"none__{model}.joblib"
        if path.exists():
            pipe = joblib.load(path)
        else:
            cfg = cv_cfg(task, model)
            seed_everything(cfg.seed)
            pipe = build_pipeline(cfg).fit(c.Xtr, c.ytr)
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, path)
    assert np.array_equal(pipe.classes_, np.arange(len(c.classes))), "labels must be 0..K-1"
    return pipe


# ---------------------------------------------------------------- attacks
def net_forward(pipe):
    """Raw rows (torch, float64) -> logits of the pipeline's net (log1p -> scaler -> net; FS none)."""
    assert "log1p" in pipe.named_steps and pipe.named_steps["fs"] == "passthrough", "net cell with FS none expected"
    sc = pipe.named_steps["scale"]
    mean, scale = (torch.as_tensor(a, device=DEVICE) for a in (sc.mean_, sc.scale_))
    net = copy.deepcopy(pipe.named_steps["clf"].net_).to(DEVICE).eval()  # the pipeline's own net stays on the CPU
    for prm in net.parameters():
        prm.requires_grad_(False)
    return lambda x: net(((x.sign() * x.abs().log1p() - mean) / scale).float())


def pgd(fwd, sp, x0: np.ndarray, y: np.ndarray, eps: float, rng, steps: int = STEPS, restarts: int = RESTARTS,
        losses: tuple = ("ce", "cw")) -> list:
    """Untargeted L-inf PGD over the primitives (derived features recomputed inside the forward pass, so their
    gradients reach the primitives), projected onto the feasible set after every step. Restart 0 starts at x0, the
    others at a random feasible point. One candidate per (loss, restart): its lowest-margin iterate."""
    if eps == 0:
        return []
    blo, bhi = box(sp, x0, eps)
    u0 = u_of(sp, x0[:, sp.prim])
    half = (u_of(sp, sp.hi[sp.prim]) - u_of(sp, sp.lo[sp.prim])) / 2
    alpha = 2.5 * np.minimum(eps, half) / steps
    t = lambda a: torch.as_tensor(a, device=DEVICE)
    x0_t, y_t, mu_t, sd_t = t(x0), t(y), t(sp.mu[sp.prim]), t(sp.sd[sp.prim])
    onehot = F.one_hot(y_t, int(fwd(x0_t[:1]).shape[1])).bool() if len(y) else None

    def logits(u):
        v = u * sd_t + mu_t
        cols, cols0 = list(x0_t.unbind(1)), list(x0_t.unbind(1))
        for k, j in enumerate(sp.prim):
            cols[j] = v[:, k].sign() * v[:, k].abs().expm1()
        derive(sp, cols, cols0)
        return fwd(torch.stack(cols, 1))

    out = []
    for loss_name in losses:
        for r in range(restarts):
            u = u0.copy() if r == 0 else project(sp, x0, rng.uniform(blo, bhi), blo, bhi)[1]
            best_u, best_m = u.copy(), np.full(len(y), np.inf)
            for s in range(steps + 1):
                ut = t(u).requires_grad_(True)
                z = logits(ut)
                true = z.gather(1, y_t[:, None])[:, 0]
                other = z.masked_fill(onehot, -torch.inf).amax(1)
                m = (true - other).detach().cpu().numpy()
                imp = m < best_m
                best_u[imp], best_m[imp] = u[imp], m[imp]
                if s == steps:
                    break
                loss = F.cross_entropy(z, y_t, reduction="sum") if loss_name == "ce" else (other - true).sum()
                g, = torch.autograd.grad(loss, ut)
                u = project(sp, x0, u + alpha * np.sign(g.cpu().numpy()), blo, bhi)[1]
            out.append(project(sp, x0, best_u, blo, bhi)[0])
    return out


def attacks(c: SimpleNamespace, pipe, white_box: bool, transfer: dict, decision: bool) -> dict:
    """{name: gen(eps, best) -> candidate raw rows}; best = the attack's kept rows at the previous eps."""
    sp, x0, n = c.sp, c.x0, len(c.ya)

    def feas_at(eps):
        blo, bhi = box(sp, x0, eps)

        def feas(u):
            x, u = project(sp, x0, u, blo, bhi)
            return finalize(x, x0), u
        return feas, blo, bhi

    def rand(eps, best):
        blo, bhi = box(sp, x0, eps)
        return [project(sp, x0, c.rng.uniform(blo, bhi), blo, bhi)[0]]

    def mimic(eps, best):
        blo, bhi = box(sp, x0, eps)
        return [project(sp, x0, u_of(sp, c.benign_tr[c.rng.integers(len(c.benign_tr), size=n)][:, sp.prim]),
                        blo, bhi)[0] for _ in range(N_MIMIC)]

    g = {"random": rand, "mimicry": mimic}
    if white_box:
        fwd = net_forward(pipe)
        g["pgd"] = lambda eps, best: pgd(fwd, sp, x0, c.ya, eps, c.rng)
    else:
        def score(eps, best):
            if eps == 0:
                return []
            feas, blo, bhi = feas_at(eps)
            u = u_of(sp, best[:, sp.prim].astype(np.float64))
            return [random_search(pipe.predict_proba, feas, c.ya, blo, bhi, u, c.rng)]
        g["score"] = score
    for src, xs in transfer.items():
        g[f"transfer_{src}"] = lambda eps, best, xs=xs: [xs[eps]]
    if decision:
        cache = {}

        def dec(eps, best):
            if not cache:
                feas = feas_at(np.inf)[0]
                starts = [u_of(sp, c.pool[c.rng.integers(len(c.pool), size=n)][:, sp.prim]) for _ in range(HSJ_STARTS)]
                cache["x"], cache["d"] = boundary_attack(lambda x: pipe.predict_proba(x).argmax(1), feas,
                                                         lambda x: dist(sp, x, x0), c.ya,
                                                         u_of(sp, x0[:, sp.prim]), starts, c.rng)
            return [np.where((cache["d"] <= eps)[:, None], cache["x"], x0)]
        g["decision"] = dec
    if os.environ.get("EVASION_FAST"):  # only the attacks of the paper's table: PGD, transfer, random baseline
        for k in ("score", "decision", "mimicry"):
            g.pop(k, None)
    return g


def report(pred: np.ndarray, c: SimpleNamespace) -> list:
    """Per family and 'all' (weighted by the test fold's family mix); the same on the 10-packet attack flows only
    (families '<f>_w10' and 'all_w10', weighted by the fold's 10-packet family mix)."""
    out = []
    for sfx, sel, weight in (("", np.ones(len(pred), bool), c.weight), ("_w10", c.w10, c.weight10)):
        rows = []
        for f in FAMILIES:
            m = (c.fam == f) & sel
            if m.any():
                rows.append({"family": f + sfx, "n": int(m.sum()), "detection": float((pred[m] != c.benign).mean()),
                             "to_benign": float((pred[m] == c.benign).mean()),
                             "acc": float((pred[m] == c.ya[m]).mean())})
        if not rows:
            continue
        w = np.array([weight[r["family"].removesuffix(sfx)] for r in rows], float)
        w /= w.sum()
        out += rows + [{"family": "all" + sfx, "n": sum(r["n"] for r in rows),
                        **{k: float(w @ [r[k] for r in rows]) for k in ("detection", "to_benign", "acc")}}]
    return out


def run_attacks(pipe, c: SimpleNamespace, gens: dict) -> tuple[list, dict, dict]:
    """Per row keep the lowest-margin candidate over the attack's candidates and every eps' <= eps.
    Returns (CSV rows, kept rows {(attack, eps): x}, predictions {(attack, eps): pred})."""
    proba = pipe.predict_proba
    label = lambda x: proba(x).argmax(1) if c.thr is None else np.where(scores(pipe, x)[:, 1] > c.thr, 1, 0)
    rows, kept, preds = [], {}, {}
    for name, gen in gens.items():
        best = c.x0f.copy()
        bm = margin(proba(best), c.ya)
        for eps in ([np.inf] if name == "mimicry" else EPS):
            for cand in gen(eps, best):
                xc = finalize(cand, c.x0)
                mc = margin(proba(xc), c.ya)
                b = mc < bm
                best[b], bm[b] = xc[b], mc[b]
            pred = label(best)
            kept[name, eps], preds[name, eps] = best.copy(), pred
            v = violations(c.sp, best, c.x0)
            d = np.abs(best.astype(np.float64) - c.x0)  # median change per primitive, raw units, over the attacked rows
            med = {f"med_{n}": float(np.median(d[:, c.sp.col[n]])) for n in c.sp.pi}
            rows += [{"attack": name, "eps": eps, **r, "violations": float(v["any"].mean()),
                      "viol_order": float(v["order"].mean()), **med} for r in report(pred, c)]
            a = next(r for r in rows if r["attack"] == name and r["eps"] == eps and r["family"] == "all")
            log.info("%s eps=%s: detection %.4f acc %.4f", name, eps, a["detection"], a["acc"])
    return rows, kept, preds


def benign_fpr(pipe, c: SimpleNamespace) -> float:
    b = c.yte == c.benign
    if c.thr is not None:
        return float((scores(pipe, c.Xte[b])[:, 1] > c.thr).mean())
    return float((pipe.predict(c.Xte[b]) != c.benign).mean())


def feasibility(c: SimpleNamespace) -> list:
    """Share of rows breaking each identity: clean, v1-style independent perturbation, projected random point."""
    share = lambda x: {k: float(v.mean()) for k, v in violations(c.sp, x, c.x0).items()}
    out = [{"fold": c.fold, "rows": "clean", "eps": 0.0, **share(c.x0f)}]
    for eps in EPS[1:]:
        blo, bhi = box(c.sp, c.x0, eps)
        out.append({"fold": c.fold, "rows": "independent", "eps": eps,
                    **share(finalize(independent(c.sp, c.x0, eps, c.rng), c.x0))})
        out.append({"fold": c.fold, "rows": "projected", "eps": eps,
                    **share(finalize(project(c.sp, c.x0, c.rng.uniform(blo, bhi), blo, bhi)[0], c.x0))})
    return out


def write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("-> %s", path)


def summarise(rows: list, keys: list) -> pd.DataFrame:
    """Mean and sd over folds / seeds of the metric columns."""
    df = pd.DataFrame(rows)
    return df.groupby(keys, sort=False)[["detection", "to_benign", "acc", "benign_fpr"]].agg(["mean", "std"])


def main(task: int, folds: list) -> None:
    out, feas, preds = [], [], {}
    for fold in folds:
        torch.manual_seed(SEED + fold)
        c = context(task, fold)
        feas += feasibility(c)
        transfer = {}
        for model in NETS + TREES:  # the MLP first: its PGD rows are the transfer source
            pipe = load_pipe(task, model, c)
            if VAL:
                c.thr = fpr_threshold(scores(pipe, c.Xval)[c.yval == c.benign, 1], VAL)
            net = model in NETS
            rows, kept, pr = run_attacks(pipe, c, attacks(c, pipe, net, {} if net else transfer, not net))
            if model == "mlp":
                transfer = {"mlp": {e: kept["pgd", e] for e in EPS}}
            fpr = benign_fpr(pipe, c)
            out += [{"fold": fold, "model": model, **r, "benign_fpr": fpr, "threshold": c.thr} for r in rows]
            preds.update({f"f{fold}_{model}_{a}_{e}": p.astype(np.int8) for (a, e), p in pr.items()})
        preds.update({f"f{fold}_y": c.ya.astype(np.int8), f"f{fold}_family": c.fam, f"f{fold}_idx": c.idx,
                      f"f{fold}_w10": c.w10})
    d = ROOT / "results" / "evasion"
    tag = os.environ.get("EVASION_TAG", "")  # one fold per process: _f0, _f1, ... (merged afterwards)
    write(d / f"task{task}{tag}.csv", out)
    write(d / f"feasibility_task{task}{tag}.csv", feas)
    summarise(out, ["model", "attack", "eps", "family"]).to_csv(d / f"task{task}{tag}_summary.csv")
    np.savez_compressed(d / f"pred_task{task}{tag}.npz", **preds)  # adversarial confusion matrices


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main(int(sys.argv[1]), [int(f) for f in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")])
