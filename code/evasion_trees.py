"""Gradient-free attacks for evasion.py v2, used on the tree ensembles (no gradients) and as a check on the nets.

Both work in evasion.py's budget space u (signed log1p + the training fold's scaler, attacker primitives only) and
take a callback feas(u) -> (rows as float32, projected u) that applies the budget box and the feature identities, so
every queried row is a feasible flow.
- random_search: score-based, on predict_proba (Square-Attack-like random search: resample k random coordinates
  uniformly in the box, keep the move if the margin does not grow; k shrinks from all coordinates to one).
- boundary_attack: decision-based, labels only (HopSkipJump-style, Chen et al. S&P 2020, L-inf variant): start from
  the feasible mimic of a flow of another class, binary-search to the boundary, estimate the boundary normal from
  random label queries and step along its sign, binary-search back. Returns the L-inf budget distance per row, so one
  run scores every eps.
"""
import numpy as np

RS_ITERS, HSJ_ITERS, HSJ_DIRS, HSJ_STARTS, BS_STEPS = 300, 20, 50, 20, 15


def margin(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """p[y] - max_{j != y} p[j]: below 0 the row is misclassified."""
    r = np.arange(len(y))
    q = p.copy()
    q[r, y] = -np.inf
    return p[r, y] - q.max(1)


def random_search(proba, feas, y, blo, bhi, u_start, rng, iters: int = RS_ITERS) -> np.ndarray:
    x, u = feas(u_start)
    m = margin(proba(x), y)
    n, p = u.shape
    for it in range(iters):
        k = max(1, round(p * (1 - it / iters)))
        sel = rng.random((n, p)).argsort(1).argsort(1) < k  # k random coordinates per row
        xc, uc = feas(np.where(sel, rng.uniform(blo, bhi), u))
        mc = margin(proba(xc), y)
        acc = (mc <= m) & (m >= 0)  # equal margins accepted (trees are flat), evading rows are frozen
        x[acc], u[acc], m[acc] = xc[acc], uc[acc], mc[acc]
    return x


def boundary_attack(predict, feas, dist, y, u0, starts, rng, iters: int = HSJ_ITERS,
                    n_dir: int = HSJ_DIRS) -> tuple[np.ndarray, np.ndarray]:
    """starts: candidate start points (list of u arrays). Returns (rows, d): d = L-inf budget distance of the closest
    adversarial row found (inf where no start was adversarial)."""
    def query(u):
        x, u = feas(u)
        return predict(x) != y, x, u

    n = len(y)
    ua, da = u0.copy(), np.full(n, np.inf)
    for s in starts:
        adv, x, u = query(s)
        d = dist(x)
        b = adv & (d < da)
        ua[b], da[b] = u[b], d[b]
    found = np.isfinite(da)

    def bsearch(ua):  # closest adversarial point on the segment u0 -> ua (ua adversarial where found)
        lo, hi = np.zeros(n), np.ones(n)
        for _ in range(BS_STEPS):
            t = (lo + hi) / 2
            adv = query(u0 + t[:, None] * (ua - u0))[0]
            hi, lo = np.where(adv, t, hi), np.where(adv, lo, t)
        return query(u0 + hi[:, None] * (ua - u0))

    adv, xb, ub = bsearch(ua)
    ok = found & adv
    db = np.where(ok, dist(xb), np.inf)
    for it in range(iters):
        delta = 0.05 * np.where(np.isfinite(db), db, 1.0)[:, None] + 1e-6
        R = rng.choice([-1.0, 1.0], (n_dir, *ub.shape))
        phi = np.stack([np.where(query(ub + delta * r)[0], 1.0, -1.0) for r in R])
        g = np.sign(((phi - phi.mean(0))[..., None] * R).mean(0))
        xi = np.where(np.isfinite(db), db, 1.0) / np.sqrt(it + 1)
        step_ok, un = np.zeros(n, bool), ub.copy()
        for _ in range(10):  # geometric step search: halve until the step lands on the adversarial side
            a, _, uc = query(ub + xi[:, None] * g)
            new = a & ~step_ok
            un[new] = uc[new]
            step_ok |= a
            xi = np.where(step_ok, xi, xi / 2)
        a, xn, unb = bsearch(np.where(step_ok[:, None], un, u0))
        dn = np.where(ok & step_ok & a, dist(xn), np.inf)
        b = dn < db
        xb[b], ub[b], db[b] = xn[b], unb[b], dn[b]
    return xb, db
