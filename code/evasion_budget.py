"""What the evasion budget allows in real units (Table S6/S7), per attack family and changeable feature.

    PYTHONPATH=code .venv/bin/python code/evasion_budget.py   # -> results/evasion/budget.csv (8-class fold-0 cell)

evasion.py bounds each primitive (and Rate) per row by x' in [(1+x)e^(-eps sd) - 1, (1+x)e^(eps sd) - 1], sd = sd of
signed log1p(x) in the nets' scaler (read here from the exported MLP header). This is additive near 0 (IAT, Std,
Variance) and a factor e^(eps sd) only for x >> 1, so the table gives the attainable change on the fold-0 test attack
flows: quantiles of the absolute change (ms for IAT, bytes for sizes, packets/s for Rate) and of x'/x (rows with x > 0).
IAT also keeps Rate inside its own ball (Rate x IAT is kept per row). The training-range cut of evasion.py is not
applied here (the budget itself), only x' >= 0.
"""
import csv
import json
from pathlib import Path

import numpy as np
from evasion import EPS, FAMILIES
from evasion_space import PRIMITIVES, box, make_space, p_of

ROOT = Path(__file__).resolve().parents[1]
UNIT = {"IAT": ("ms", 1e3), "Rate": ("pkt/s", 1.0), "Time_To_Live": ("TTL", 1.0)}  # the rest: bytes


def main() -> None:
    cell = ROOT / "models/board/task8/none__mlp"
    m = json.loads((cell / "meta.json").read_text())
    names, classes = m["raw_features"], m["classes"]
    b = (cell / "c" / "model.bin").read_bytes()
    head = np.frombuffer(b, np.int32, 8)
    assert head[0] == 0x1D5C and (head[1] >> 8) & 1, "want the log1p header of a net cell"
    d = int(head[2])
    assert d == len(names), "header and meta.json disagree on the feature count"
    mu = np.frombuffer(b, np.float32, d, 32).astype(np.float64)  # header, mean[d], then scale[d]
    sd = np.frombuffer(b, np.float32, d, 32 + 4 * d).astype(np.float64)
    sp = make_space(names, mu, sd, np.zeros(d), np.full(d, np.inf))
    X = np.load(cell / "X_test.npy").astype(np.float64)
    fam = np.asarray(classes)[np.load(cell / "y_test.npy")]
    feats = [n for n in PRIMITIVES if n in sp.col] + (["Rate"] if "Rate" in sp.col else [])
    rows = []
    for eps in [e for e in EPS if 0 < e < np.inf]:
        blo, bhi = box(sp, X, eps)
        lo, hi = {n: p_of(sp, blo)[:, k] for n, k in sp.pi.items()}, {n: p_of(sp, bhi)[:, k] for n, k in sp.pi.items()}
        if "Rate" in sp.col:  # Rate = c / IAT over IAT's attainable range
            c = X[:, sp.col["Rate"]] * X[:, sp.col["IAT"]]
            with np.errstate(divide="ignore"):
                lo["Rate"], hi["Rate"] = c / hi["IAT"], c / lo["IAT"]
        for f in FAMILIES:
            r = fam == f
            for n in feats:
                x, s = X[r, sp.col[n]], UNIT.get(n, ("B", 1.0))
                up, down = (hi[n][r] - x) * s[1], (x - lo[n][r]) * s[1]
                pos = x > 0
                q = lambda a: np.quantile(a, [0.5, 0.9]) if len(a) else [np.nan, np.nan]
                rows.append({"eps": eps, "family": f, "feature": n, "unit": s[0], "n": int(r.sum()),
                             "x_q50": float(q(x * s[1])[0]),
                             **{f"{k}_q{p}": round(float(v), 6) for k, a in
                                (("abs_up", up), ("abs_down", down), ("rel_up", hi[n][r][pos] / x[pos]),
                                 ("rel_down", lo[n][r][pos] / x[pos])) for p, v in zip((50, 90), q(a))}})
    out = ROOT / "results/evasion/budget.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(out)


def binary_table() -> None:
    """Table evunits: binary task, fold 0, all test attack flows; the budget of evasion.py cut to the
    training range (box()). Median of the flows' value and of the largest decrease / increase, and the share of
    flows whose IAT may grow more than tenfold."""
    from evasion import context
    c = context(2, 0)
    sp, X = c.sp, c.Xte[c.yte != c.benign].astype(np.float64)
    rows = []
    for eps in (0.25, 0.5):
        blo, bhi = box(sp, X, eps)
        lo, hi = p_of(sp, blo), p_of(sp, bhi)
        for n, k in sp.pi.items():
            x, s = X[:, sp.col[n]], UNIT.get(n, ("B", 1.0))
            i = sp.pi["IAT"]
            rows.append({"eps": eps, "feature": n, "unit": s[0], "n": len(x), "median": float(np.median(x) * s[1]),
                         "down_q50": float(np.median(x - lo[:, k]) * s[1]), "up_q50": float(np.median(hi[:, k] - x) * s[1]),
                         "iat_x10_share": float((hi[:, i] > 10 * X[:, sp.col["IAT"]]).mean())})
    out = ROOT / "results/evasion/budget_task2.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    import sys
    binary_table() if sys.argv[1:] == ["2"] else main()
