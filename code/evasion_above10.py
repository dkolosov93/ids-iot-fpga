"""Binary detection rate under attack on the attack flows with more than 10 packets (Section 5.5), folds 0-2.

    PYTHONPATH=code .venv/bin/python code/evasion_above10.py   # after merge_ev.py -> results/evasion/above10_task2.csv

Same weighting as evasion.py report(): per family, then by the test fold's family mix of the selected rows. The
all-row and 10-packet values are recomputed too and must equal results/evasion/task2.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

EV = Path("results/evasion")
ATTACKS = ("random", "mimicry", "pgd", "score", "transfer_mlp", "decision")


def rate(ok: np.ndarray, sel: np.ndarray, fam: np.ndarray, pop_fam: np.ndarray) -> float:
    """Share of ok on the selected attacked rows per family, weighted by the family counts of the test-fold rows."""
    fs = [g for g in np.unique(fam) if (sel & (fam == g)).any()]
    return np.average([ok[sel & (fam == g)].mean() for g in fs], weights=[(pop_fam == g).sum() for g in fs])


def main() -> None:
    index = pd.read_csv("data/sample_index.csv.gz")
    win = np.load("results/cv/task2/none__mlp/oof.npz")["window"]  # packets per window
    assert len(index) == len(win)
    ref = pd.read_csv(EV / "task2.csv").set_index(["fold", "model", "attack", "eps", "family"])["acc"]
    preds = [np.load(EV / f"pred_task2_f{f}.npz", allow_pickle=True) for f in range(3)]
    family = {}
    for f, z in enumerate(preds):
        family.update(zip(index.label.values[z[f"f{f}_idx"]], z[f"f{f}_family"].astype(str)))
    fam_all = index.label.map(family).to_numpy()  # NaN for benign rows
    out = []
    for f, z in enumerate(preds):
        test = index.fold_t2_r0.to_numpy() == f
        y, w10, fam = z[f"f{f}_y"], z[f"f{f}_w10"], z[f"f{f}_family"].astype(str)

        for key in z.files:
            name, _, eps = key.removeprefix(f"f{f}_").rpartition("_")
            attack = next((a for a in ATTACKS if name.endswith("_" + a)), None)
            if attack is None or eps == "inf":
                continue
            model, ok = name.removesuffix("_" + attack), z[key] == y
            r = {"all": rate(ok, np.ones(len(y), bool), fam, fam_all[test]),
                 "all_w10": rate(ok, w10, fam, fam_all[test & (win <= 10)])}
            for k, v in r.items():
                assert abs(v - ref[f, model, attack, float(eps), k]) < 1e-3, (key, k, v)
            out.append({"fold": f, "model": model, "attack": attack, "eps": float(eps), **r,
                        "above10": rate(ok, ~w10, fam, fam_all[test & (win > 10)])})
    t = pd.DataFrame(out).groupby(["model", "attack", "eps"])[["all", "all_w10", "above10"]].mean() * 100
    t.round(2).to_csv(EV / "above10_task2.csv")
    print(t.xs(0.5, level="eps").round(2))


if __name__ == "__main__":
    main()
