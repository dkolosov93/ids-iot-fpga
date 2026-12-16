"""Defences for the 8-class evasion test, checked with the evasion.py v2 attacks.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=code .venv/bin/python code/adv_train.py 8 [0,1,2]   # task, seeds
        -> results/evasion/defence_task8.csv (+ _summary.csv: mean / sd over seeds)

Per seed, each fold-0 board net (FS none) gets two fine-tunes on its SMOTE-balanced training fold:
1. adversarial training (Madry et al.): each minibatch half clean, half PGD copies of its attack rows (EPS_TRAIN in the
   nets' input units on the changeable features, Number excluded, the training range as the box, STEPS_TRAIN steps),
   AdamW + cosine LR, early stopping on the clean + PGD loss of a 10% validation split, best weights restored;
2. control: a clean fine-tune for exactly as many epochs as (1) ran (best clean-val weights restored), which separates
   the defence from the extra training.
3. LightGBM refit on the training fold plus feasible PGD copies of its attack rows crafted on the standard MLP.
Every model is then attacked on fold 0 as in evasion.py: random, mimicry, white-box PGD (STEPS steps, restarts, CE +
CW; nets), the standard nets' PGD rows transferred, the score-based black-box search, and (LightGBM) the decision-based
attack; clean accuracy / macro-F1 / benign FPR on the whole test fold. Nothing here sees the test fold before scoring.
"""
import copy
import logging
import sys
from functools import partial

import joblib
import numpy as np
import torch
from evasion import (NETS, ROOT, attacks, benign_fpr, context, cv_cfg, load_pipe, net_forward,
                     pgd, run_attacks, summarise, write)
from evasion_space import CHANGEABLE
from imblearn.over_sampling import SMOTE
from libs.models import build_pipeline, smote_targets
from libs.nets import DEVICE
from libs.utils import seed_everything
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

log = logging.getLogger(__name__)
EPS_TRAIN, STEPS_TRAIN, EPOCHS, PATIENCE = 0.25, 7, 30, 5


def pgd_train(net, z, y, mask, lo, hi, eps, steps):
    """Untargeted PGD on a training batch (torch tensors on DEVICE), random start inside the ball."""
    x0 = z.detach()
    x = (x0 + eps * (2 * torch.rand_like(x0) - 1) * mask).clamp(lo, hi)
    for _ in range(steps):
        x.requires_grad_(True)
        g, = torch.autograd.grad(F.cross_entropy(net(x), y), x)
        with torch.no_grad():
            x = x + (eps / 4) * g.sign() * mask
            x = torch.max(torch.min(x, x0 + eps), x0 - eps).clamp(lo, hi)
    return x.detach()


def finetune(net, Z, y, attack_rows, mask, lo, hi, cfg, adv: bool, epochs: int = EPOCHS,
             patience: int = PATIENCE) -> tuple:
    """Returns (net, epochs run). adv=False: clean minibatches only (the control)."""
    net = net.to(DEVICE)
    Zt, yt = torch.as_tensor(Z, device=DEVICE), torch.as_tensor(y, device=DEVICE)
    is_att = torch.as_tensor(attack_rows, device=DEVICE)
    m, lo_t, hi_t = (torch.as_tensor(a, device=DEVICE) for a in (mask, lo, hi))
    tr, va = train_test_split(np.arange(len(y)), test_size=cfg["val_frac"], stratify=y, random_state=cfg["seed"])
    tr_t, va_t = torch.as_tensor(tr, device=DEVICE), torch.as_tensor(va, device=DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def batch_loss(idx):
        clean = F.cross_entropy(net(Zt[idx]), yt[idx])
        if not adv:
            return clean
        a = idx[is_att[idx]]
        was = net.training
        net.eval()  # craft with frozen BatchNorm statistics
        xa = pgd_train(net, Zt[a], yt[a], m, lo_t, hi_t, EPS_TRAIN, STEPS_TRAIN)
        net.train(was)
        return 0.5 * clean + 0.5 * F.cross_entropy(net(xa), yt[a])

    best, best_loss, wait, ep = None, float("inf"), 0, 0
    for ep in range(epochs):
        net.train()
        for idx in tr_t[torch.randperm(len(tr_t), device=DEVICE)].split(cfg["batch_size"]):
            opt.zero_grad()
            batch_loss(idx).backward()
            opt.step()
        sched.step()
        net.eval()
        loss = sum(batch_loss(i).item() * len(i) for i in va_t.split(8192)) / len(va)
        log.info("epoch %d (%s): val loss %.4f", ep + 1, "adv" if adv else "clean", loss)
        if loss < best_loss:
            best, best_loss, wait = {k: v.detach().clone() for k, v in net.state_dict().items()}, loss, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best)
    return net.cpu().eval(), ep + 1


def main(task: int, seeds: list) -> None:
    c = context(task, 0)
    benign, sp = c.benign, c.sp
    mask = np.array([n in CHANGEABLE for n in c.names], np.float32)  # Number is not changeable
    out = []

    def evaluate(name, defence, seed, pipe, net: bool, transfer: dict, decision: bool = False):
        pred_all = pipe.predict(c.Xte)
        clean = {"acc_test": float((pred_all == c.yte).mean()),
                 "macro_f1_test": float(f1_score(c.yte, pred_all, average="macro")), "benign_fpr": benign_fpr(pipe, c)}
        rows, kept, _ = run_attacks(pipe, c, attacks(c, pipe, net, transfer, decision))
        out.extend({"seed": seed, "model": name, "defence": defence, **r, **clean} for r in rows)
        return kept

    for seed in seeds:
        seed_everything(seed)
        c.rng = np.random.default_rng(seed)  # attack randomness (starts, restarts) per seed
        base = {m: load_pipe(task, m, c) for m in NETS}
        # standard nets first: their PGD rows are the transfer sources for every defended model
        transfer = {m: {e: k for (a, e), k in evaluate(m, "none", seed, base[m], True, {}).items() if a == "pgd"}
                    for m in NETS}
        for model in NETS:
            pipe0 = base[model]
            sc, clf = pipe0[:-1], pipe0.named_steps["clf"]
            cfg_m = cv_cfg(task, model)
            Ztr = sc.transform(c.Xtr).astype(np.float32)
            smote = SMOTE(sampling_strategy=partial(smote_targets, cap=cfg_m.smote.max_per_class),
                          k_neighbors=cfg_m.smote.k_neighbors, random_state=seed)
            Zb, yb = smote.fit_resample(Ztr, c.ytr)
            yi = np.searchsorted(clf.classes_, yb).astype(np.int64)
            lo, hi = Ztr.min(0), Ztr.max(0)  # training range: no test information in the box
            cfg_ft = {**dict(clf.cfg), "seed": seed}
            torch.manual_seed(seed)
            net_at, n_ep = finetune(copy.deepcopy(clf.net_), Zb.astype(np.float32), yi, yb != benign, mask, lo, hi,
                                    cfg_ft, adv=True)
            torch.manual_seed(seed)
            net_ft, _ = finetune(copy.deepcopy(clf.net_), Zb.astype(np.float32), yi, yb != benign, mask, lo, hi,
                                 cfg_ft, adv=False, epochs=n_ep, patience=n_ep)
            for defence, net in (("clean_finetune", net_ft), ("adv_training", net_at)):
                pipe = copy.deepcopy(pipe0)
                pipe.named_steps["clf"].net_ = net
                joblib.dump(pipe, ROOT / "models/board" / f"task{task}" / f"none__{model}" /
                            f"pipeline_{'at' if defence == 'adv_training' else 'ft'}_seed{seed}.joblib")
                evaluate(model, defence, seed, pipe, True, transfer)

        # LightGBM with feasible PGD copies of its training attack rows, crafted on the standard MLP (one restart, CE)
        att = np.flatnonzero(c.ytr != benign)
        x0 = c.Xtr[att].astype(np.float64)
        xadv = pgd(net_forward(base["mlp"]), sp, x0, c.ytr[att], EPS_TRAIN, np.random.default_rng(seed),
                   restarts=1, losses=("ce",))[0].astype(c.Xtr.dtype)
        cfg_l = cv_cfg(task, "lgbm")
        cfg_l.seed = seed
        seed_everything(seed)
        aug = build_pipeline(cfg_l).fit(np.vstack([c.Xtr, xadv]), np.concatenate([c.ytr, c.ytr[att]]))
        joblib.dump(aug, ROOT / "models/board" / f"task{task}" / "none__lgbm" / f"pipeline_aug_seed{seed}.joblib")
        for defence, pipe in (("none", load_pipe(task, "lgbm", c)), ("adv_augmentation", aug)):
            evaluate("lgbm", defence, seed, pipe, False, transfer, decision=True)

    d = ROOT / "results" / "evasion"
    write(d / f"defence_task{task}.csv", out)
    summarise(out, ["model", "defence", "attack", "eps", "family"]).to_csv(d / f"defence_task{task}_summary.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main(int(sys.argv[1]), [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")])
