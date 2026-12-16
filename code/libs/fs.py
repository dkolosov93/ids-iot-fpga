"""Feature selection / extraction: none, ReliefF, LASSO, mRMR, PCA, autoencoder."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

from .nets import train


def _relieff(X: np.ndarray, y: np.ndarray, cfg: dict) -> np.ndarray:
    from skrebate import ReliefF
    r = ReliefF(n_features_to_select=cfg["k"], n_neighbors=cfg["n_neighbors"], n_jobs=cfg["n_jobs"])
    return r.fit(X, y).top_features_


# the variant the paper names: FCQ, i.e. F-statistic relevance over the mean absolute Pearson correlation with the
# already selected features (mrmr-selection 0.2.8 defaults, spelled out so a package upgrade cannot change them)
MRMR_VARIANT = {"relevance": "f", "redundancy": "c", "denominator": "mean"}


def _mrmr(X: np.ndarray, y: np.ndarray, cfg: dict) -> np.ndarray:
    from mrmr import mrmr_classif
    return np.array(mrmr_classif(X=pd.DataFrame(X), y=pd.Series(y), K=cfg["k"], show_progress=False, **MRMR_VARIANT))


def _lasso(X: np.ndarray, y: np.ndarray, cfg: dict) -> np.ndarray:
    lr = LogisticRegression(penalty="l1", solver="saga", C=cfg["C"], max_iter=cfg["max_iter"])
    return np.argsort(-np.abs(lr.fit(X, y).coef_).sum(0))


def _lgbm_gain(X: np.ndarray, y: np.ndarray, cfg: dict) -> np.ndarray:
    from lightgbm import LGBMClassifier
    m = LGBMClassifier(n_estimators=cfg["n_estimators"], n_jobs=cfg["n_jobs"], importance_type="gain",
                       verbose=-1, random_state=cfg["seed"])
    return np.argsort(-m.fit(X, y).feature_importances_)


RANKERS: dict[str, Callable[[np.ndarray, np.ndarray, dict], np.ndarray]] = {
    "relieff": _relieff, "mrmr": _mrmr, "lasso": _lasso, "lgbm_gain": _lgbm_gain,
}


class RankSelector(SelectorMixin, BaseEstimator):
    """Keeps the top-k features of a ranking fitted on at most n_fit stratified rows (keep_frac: that share of the
    available features instead of k)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def fit(self, X: np.ndarray, y: np.ndarray) -> RankSelector:
        n = self.cfg.get("n_fit")
        if n and len(X) > n:
            X, _, y, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=self.cfg["seed"])
        f = self.cfg.get("keep_frac")
        k = max(1, int(f * X.shape[1])) if f else self.cfg["k"]
        top = RANKERS[self.cfg["method"]](X, y, self.cfg)[:k]
        self.mask_ = np.isin(np.arange(X.shape[1]), top)
        return self

    def _get_support_mask(self) -> np.ndarray:
        return self.mask_


class AESelector(TransformerMixin, BaseEstimator):
    """Undercomplete autoencoder; transform() is the k-dim bottleneck."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> AESelector:
        d, h, k = X.shape[1], self.cfg["hidden"], self.cfg["k"]
        self.enc_ = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k))
        dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, d))
        X = np.asarray(X, np.float32)
        train(nn.Sequential(self.enc_, dec), X, X, nn.MSELoss(), self.cfg)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Bottleneck in float64, each layer as bias + sum over inputs in order (ps_c.c does the same ops), so the
        features do not depend on a BLAS summation order: in float32, sgemm vs numpy differ by ~2e-7 and trees split
        between near-identical rows flip on that (0.4-0.6 % of test flows)."""
        h = np.asarray(X, np.float32).astype(np.float64)
        lin = [m for m in self.enc_ if isinstance(m, nn.Linear)]
        for i, m in enumerate(lin):
            W, b = m.weight.detach().double().numpy(), m.bias.detach().double().numpy()
            o = np.tile(b, (len(h), 1))
            for j in range(W.shape[1]):
                o += h[:, j:j + 1] * W[:, j]
            h = np.maximum(o, 0) if i < len(lin) - 1 else o
        return h.astype(np.float32)


class ExactPCA(PCA):
    """A fitted PCA whose transform runs as AESelector's: float64, bias first, then the inputs in order, the op order
    ps_c.c repeats (proj64), so Python and C give bit-identical features. Board export only (export_board.py swaps it
    in after fitting): with sklearn's float32 BLAS projection 0.9-1.3% of the C port's tree predictions flipped."""

    @classmethod
    def of(cls, pca: PCA) -> ExactPCA:
        e = cls.__new__(cls)
        e.__dict__.update(pca.__dict__)
        return e

    def layer(self) -> tuple[np.ndarray, np.ndarray]:
        """(W^T [d][k], b [k]) in float64: (x - mean) C^T = x C^T - mean C^T."""
        C = np.asarray(self.components_, np.float64)
        return C.T.copy(), -(np.asarray(self.mean_, np.float64) @ C.T)

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert not self.whiten
        Wt, b = self.layer()
        h = np.asarray(X, np.float32).astype(np.float64)
        o = np.tile(b, (len(h), 1))
        for j in range(Wt.shape[0]):
            o += h[:, j:j + 1] * Wt[j]
        return o.astype(np.float32)


def build_fs(name: str, cfg: dict):
    if name == "none":
        return "passthrough"
    if name == "pca":
        return PCA(n_components=cfg["k"], random_state=cfg["seed"])
    if name == "ae":
        return AESelector(cfg)
    if name in RANKERS:
        return RankSelector({**cfg, "method": name})
    raise ValueError(f"unknown fs: {name}")
