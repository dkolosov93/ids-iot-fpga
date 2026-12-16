"""Model comparison on the repeated CV of the FS-none cells.

    .venv/bin/python code/stats.py [TOP]        # TOP: a bare integer, default 5 (code/stats.py 8)
                                                # -> results/stats/{pairwise.csv, ranks.csv}

CV folds overlap in their training rows, so fold scores are not independent: tests use the Nadeau-Bengio corrected
resampled t-test (variance x (1/n + n_test/n_train)) and the Bayesian correlated t-test (Corani & Benavoli 2015,
rho = 1/k, ROPE +-1 macro-F1 point), for every pair of the TOP models per task (Holm within a task). Average ranks
over the repeat x fold blocks are descriptive only (Friedman/Nemenyi assume independent blocks).
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CV = Path("results/cv")
OUT = Path("results/stats")
MODELS = ["lr", "nb", "knn", "svm_linear", "svm_poly", "svm_rbf", "dt", "rf", "et", "xgb", "lgbm", "mlp", "dnn", "cnn"]
ROPE = 0.01  # macro-F1 is stored as a fraction: 1 point


def corrected_ttest(d: np.ndarray, k: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) / Bouckaert & Frank (2004) for r x k-fold CV: (t, two-sided p), df = n - 1."""
    n = len(d)
    se = np.sqrt((1 / n + 1 / (k - 1)) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else np.sign(d.mean()) * np.inf
    return float(t), float(2 * stats.t.sf(abs(t), n - 1))


def bayes_correlated(d: np.ndarray, k: int, rope: float = ROPE) -> tuple[float, float, float]:
    """Corani & Benavoli (2015): posterior of the mean difference is Student t(n - 1, mean, (1/n + rho/(1-rho)) s^2),
    rho = 1/k. Returns P(A worse), P(within ROPE), P(A better) for d = A - B."""
    n = len(d)
    scale = np.sqrt((1 / n + 1 / (k - 1)) * d.var(ddof=1))
    if scale == 0:
        m = d.mean()
        return float(m < -rope), float(abs(m) <= rope), float(m > rope)
    post = stats.t(n - 1, loc=d.mean(), scale=scale)
    left, right = post.cdf(-rope), post.sf(rope)
    return float(left), float(1 - left - right), float(right)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def load(task: int) -> pd.DataFrame:
    """repeat x fold macro-F1 per model; folds.csv written before repeated CV has no repeat column (= repeat 0)."""
    cols = {}
    for m in MODELS:
        f = CV / f"task{task}" / f"none__{m}" / "folds.csv"
        if f.exists():
            d = pd.read_csv(f)
            cols[m] = d.assign(repeat=d.get("repeat", 0)).set_index(["repeat", "fold"])["macro_f1"]
    F = pd.DataFrame(cols).sort_index()
    assert not F.isna().any().any(), f"task {task}: models differ in their repeat/fold sets"
    return F


def main(top: int = 5) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pairs, ranks = [], []
    for task in (2, 8, 34):
        F = load(task)
        k = F.index.get_level_values("fold").nunique()
        r = F.rank(axis=1, ascending=False).mean()  # rank 1 = best macro-F1 in a block
        ranks += [{"task": task, "model": m, "avg_rank": r[m], "macro_f1_mean": F[m].mean(), "n_runs": len(F)}
                  for m in F]
        best = F.mean().sort_values(ascending=False).index[:top]
        rows = []
        for a, b in combinations(best, 2):
            d = (F[a] - F[b]).to_numpy()
            t, p = corrected_ttest(d, k)
            pl, pr, pg = bayes_correlated(d, k)
            rows.append({"task": task, "a": a, "b": b, "n_runs": len(d), "k": k, "mean_diff": d.mean(),
                         "nb_t": t, "nb_p": p, "p_a_worse": pl, "p_rope": pr, "p_a_better": pg})
        for row, ph in zip(rows, holm(np.array([x["nb_p"] for x in rows]))):
            row["nb_p_holm"] = ph
        pairs += rows
    pd.DataFrame(pairs).to_csv(OUT / "pairwise.csv", index=False)
    pd.DataFrame(ranks).to_csv(OUT / "ranks.csv", index=False)
    print(pd.DataFrame(pairs).to_string(index=False))


def _self_check() -> None:
    d = np.array([0.02, 0.01, 0.03, 0.02, 0.00, 0.02, 0.01, 0.03, 0.02, 0.04])
    t, p = corrected_ttest(d, 10)
    assert abs(t - d.mean() / np.sqrt((0.1 + 1 / 9) * d.var(ddof=1))) < 1e-12 and 0 < p < 1
    assert abs(sum(bayes_correlated(d, 10)) - 1) < 1e-12


if __name__ == "__main__":
    _self_check()
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
