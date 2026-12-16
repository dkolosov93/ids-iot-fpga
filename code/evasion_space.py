"""Feasible space of the evasion test (evasion.py): budget units, derived identities, per-row bounds, projection.

Budget unit u = (signed log1p(x) - mean) / sd with the deployed MLP pipeline's fitted scaler (evasion.context()).
"""
from types import SimpleNamespace

import numpy as np
from libs.nets import signed_expm1, signed_log1p

PRIMITIVES = ["Header_Length", "Time_To_Live", "Min", "Max", "AVG", "Std", "IAT"]  # what the attacker sets
DERIVED = ["Tot size", "Tot sum", "Variance", "Rate"]  # recomputed from the primitives (derive())
CHANGEABLE = PRIMITIVES + DERIVED


def make_space(names: list, mu: np.ndarray, sd: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> SimpleNamespace:
    """Budget space of one fold: mu / sd of signed log1p (the deployed MLP's fitted scaler), lo / hi the raw training
    range."""
    col = {n: i for i, n in enumerate(names)}
    assert {"Min", "Max", "AVG", "Std", "IAT"} <= col.keys(), "evasion needs the size / timing primitives"
    prim = np.array([col[n] for n in PRIMITIVES if n in col])
    budgeted = np.r_[prim, [col["Rate"]] if "Rate" in col else []].astype(int)
    return SimpleNamespace(names=names, col=col, prim=prim, pi={names[j]: k for k, j in enumerate(prim)},
                           budgeted=budgeted, changeable=np.array([col[n] for n in CHANGEABLE if n in col]),
                           mu=mu, sd=np.where(sd > 0, sd, 1.0), lo=lo, hi=hi)


def u_of(sp, p: np.ndarray) -> np.ndarray:
    """Raw primitives -> budget units."""
    return (signed_log1p(p) - sp.mu[sp.prim]) / sp.sd[sp.prim]


def p_of(sp, u: np.ndarray) -> np.ndarray:
    return signed_expm1(u * sp.sd[sp.prim] + sp.mu[sp.prim])


def derive(sp, cols: list, cols0: list) -> None:
    """Recompute the derived columns in place in the column list (works for numpy and torch columns)."""
    c = sp.col
    if "Tot size" in c:
        cols[c["Tot size"]] = cols[c["AVG"]]
    if "Tot sum" in c and "Number" in c:
        cols[c["Tot sum"]] = cols[c["AVG"]] * cols[c["Number"]]
    if "Variance" in c:
        cols[c["Variance"]] = cols[c["Std"]] ** 2
    if "Rate" in c:
        cols[c["Rate"]] = cols0[c["Rate"]] * cols0[c["IAT"]] / cols[c["IAT"]].clip(min=1e-12)


def assemble(sp, x0: np.ndarray, p: np.ndarray) -> np.ndarray:
    cols = list(x0.T)
    for k, j in enumerate(sp.prim):
        cols[j] = p[:, k]
    derive(sp, cols, list(x0.T))
    return np.stack(cols, 1)


def box(sp, x0: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-row bounds on the primitives in u: the eps ball cut to the training range; IAT also keeps Rate in its own
    ball (Rate = c / IAT, rows with c > 0). The row's own value is always inside."""
    u0 = u_of(sp, x0[:, sp.prim])
    tlo, thi = u_of(sp, sp.lo[sp.prim]), u_of(sp, sp.hi[sp.prim])
    blo, bhi = np.maximum(u0 - eps, tlo), np.minimum(u0 + eps, thi)
    if "Rate" in sp.col:
        r, i, k = sp.col["Rate"], sp.col["IAT"], sp.pi["IAT"]
        ur = lambda v: (signed_log1p(v) - sp.mu[r]) / sp.sd[r]
        xr = lambda w: signed_expm1(w * sp.sd[r] + sp.mu[r])
        ur0 = ur(x0[:, r])
        rlo = xr(np.minimum(np.maximum(ur0 - eps, ur(sp.lo[r])), ur0))
        rhi = xr(np.maximum(np.minimum(ur0 + eps, ur(sp.hi[r])), ur0))
        c = x0[:, r] * x0[:, i]
        ui = lambda v: (signed_log1p(v) - sp.mu[i]) / sp.sd[i]
        pos = c > 0  # Rate x IAT = 0: no coupling (0 / 0 would make the bound NaN)
        with np.errstate(divide="ignore"):
            blo[pos, k] = np.maximum(blo[pos, k], ui(c[pos] / rhi[pos]))
            bhi[pos, k] = np.minimum(bhi[pos, k], ui(c[pos] / rlo[pos]))
    return np.minimum(blo, u0), np.maximum(bhi, u0)


def feasible(sp, p: np.ndarray, rtol: float = 1e-7) -> np.ndarray:
    mn, mx, a, s = (p[:, sp.pi[n]] for n in ("Min", "Max", "AVG", "Std"))
    tol = rtol * (np.abs(mx) + 1)
    return (mn <= a + tol) & (a <= mx + tol) & (s <= mx - mn + tol)


def project(sp, x0: np.ndarray, u: np.ndarray, blo: np.ndarray, bhi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Box clip, repair Min <= AVG <= Max and Std <= Max - Min, then pull rows that still break them back towards x0
    along the raw segment (a convex set holding x0, so bisection finds a feasible point). Returns (raw rows, u)."""
    u = np.clip(u, blo, bhi)
    p, p0 = p_of(sp, u), x0[:, sp.prim]
    i = sp.pi
    mn, mx = p[:, i["Min"]], p[:, i["Max"]]
    p[:, i["AVG"]] = np.clip(p[:, i["AVG"]], np.minimum(mn, mx), np.maximum(mn, mx))
    p[:, i["Std"]] = np.minimum(p[:, i["Std"]], np.abs(mx - mn))
    p = np.clip(p, p_of(sp, blo), p_of(sp, bhi))
    bad = ~feasible(sp, p)
    if bad.any():
        d, q0 = p[bad] - p0[bad], p0[bad]
        lo, hi = np.zeros(len(d)), np.ones(len(d))
        for _ in range(30):
            t = (lo + hi) / 2
            ok = feasible(sp, q0 + t[:, None] * d)
            lo, hi = np.where(ok, t, lo), np.where(ok, hi, t)
        p[bad] = q0 + lo[:, None] * d
    return assemble(sp, x0, p), u_of(sp, p)


def finalize(x: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """float32 rows; numerically unchanged cells keep their exact raw value (tree splits sit on float32 values)."""
    return np.where(np.abs(x - x0) <= 1e-6 * np.abs(x0), x0, x).astype(np.float32)


def dist(sp, x: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """L-inf distance in budget units over the budgeted columns (primitives + Rate)."""
    b = sp.budgeted
    return (np.abs(signed_log1p(x[:, b].astype(np.float64)) - signed_log1p(x0[:, b])) / sp.sd[b]).max(1)


def violations(sp, x: np.ndarray, x0: np.ndarray) -> dict:
    """Per identity, which rows break it (rtol 1e-5, after the float32 cast)."""
    x = x.astype(np.float64)
    g = lambda n: x[:, sp.col[n]]
    far = lambda a, b: np.abs(a - b) > 1e-5 * np.abs(b) + 1e-9
    v = {"order": ~feasible(sp, x[:, sp.prim], 1e-5)}
    if "Tot size" in sp.col:
        v["tot_size"] = far(g("Tot size"), g("AVG"))
    if "Tot sum" in sp.col and "Number" in sp.col:
        v["tot_sum"] = far(g("Tot sum"), g("AVG") * g("Number"))
    if "Variance" in sp.col:
        v["variance"] = far(g("Variance"), g("Std") ** 2)
    if "Rate" in sp.col:
        v["rate_iat"] = far(g("Rate") * g("IAT"), x0[:, sp.col["Rate"]] * x0[:, sp.col["IAT"]])
    b = sp.budgeted
    lo, hi = np.minimum(sp.lo[b], x0[:, b]), np.maximum(sp.hi[b], x0[:, b])
    tol = 1e-5 * np.abs(x0[:, b]) + 1e-9
    v["box"] = ((x[:, b] < lo - tol) | (x[:, b] > hi + tol)).any(1)
    v["any"] = np.logical_or.reduce(list(v.values()))
    return v


def independent(sp, x0: np.ndarray, eps: float, rng) -> np.ndarray:
    """The v1 perturbation, for the feasibility report: every changeable column moved on its own, range-clipped."""
    ch = sp.changeable
    L0, Llo, Lhi = signed_log1p(x0[:, ch]), signed_log1p(sp.lo[ch]), signed_log1p(sp.hi[ch])
    L = L0 + eps * sp.sd[ch] * rng.uniform(-1, 1, L0.shape) if np.isfinite(eps) else rng.uniform(Llo, Lhi, L0.shape)
    x = x0.copy()
    x[:, ch] = signed_expm1(np.clip(L, Llo, Lhi))
    return x
