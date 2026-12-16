"""Classifier registry and the [signed log1p] -> scale -> SMOTE -> [subsample] -> FS -> classifier pipeline."""
from __future__ import annotations

from collections import Counter
from functools import partial

import numpy as np
from imblearn import FunctionSampler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from omegaconf import DictConfig, OmegaConf
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .data import load_task
from .fs import build_fs
from .nets import TorchClassifier, signed_expm1, signed_log1p
from .utils import seed_everything

RESAMPLE = ("smote", "none", "class_weight")  # imbalance ablation arms; smote = the main protocol


class ExactKNN(KNeighborsClassifier):
    """k-NN whose answer does not hang on float rounding (sklearn's GEMM distances pick among near-duplicate training
    rows by rounding noise; its predict() and kneighbors() disagree on 1.6 % of 8-class mrmr flows). Squared distances
    in float64 summed feature by feature in order, ties to the lower training index, vote ties to the lower class:
    ps_c.c knn() does exactly these ops, so C and Python agree bit for bit."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float32).astype(np.float64)
        F, y, k = np.asarray(self._fit_X, np.float32).astype(np.float64), self._y, self.n_neighbors
        P = np.zeros((len(X), len(self.classes_)))
        for a in range(0, len(X), 1024):
            x = X[a:a + 1024]
            D = np.zeros((len(x), len(F)))
            for j in range(F.shape[1]):
                D += (x[:, j:j + 1] - F[:, j]) ** 2
            nn = np.argsort(D, 1, kind="stable")[:, :k]
            for c in range(len(self.classes_)):
                P[a:a + 1024, c] = (y[nn] == c).sum(1) / k
        return P

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]


class BalancedXGB(XGBClassifier):
    """XGBoost has no class_weight: 'balanced' sample weights instead (class_weight arm of the ablation)."""

    def fit(self, X, y, **kw):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y), **kw)


class ValPipeline(Pipeline):
    """For the nets: the early-stopping validation rows are real training-fold rows held out before the pipeline
    sees the fold, so SMOTE never touches them (no synthetic rows, the fold's own class mix). The preceding steps are
    fitted on the rest; the classifier pulls the held-out rows through them when its fit starts."""

    def fit(self, X, y=None, **params):
        clf = self.steps[-1][1]
        if not isinstance(clf, TorchClassifier):
            return super().fit(X, y, **params)
        c = clf.cfg
        tr, va = train_test_split(np.arange(len(y)), test_size=c["val_frac"], stratify=y, random_state=c["seed"])
        clf.val_rows = lambda: (self[:-1].transform(X[va]), y[va])  # transform skips the samplers
        try:
            return super().fit(X[tr], y[tr], **params)
        finally:
            clf.val_rows = None  # the closure holds the whole fold and would not pickle


MODELS = {
    "lr": LogisticRegression, "nb": GaussianNB, "knn": ExactKNN,
    "svm_linear": LinearSVC, "svm_poly": SVC, "svm_rbf": SVC,
    "dt": DecisionTreeClassifier, "rf": RandomForestClassifier, "et": ExtraTreesClassifier,
    "rf_small": RandomForestClassifier, "et_small": ExtraTreesClassifier,
    "xgb": XGBClassifier, "xgb_hw": XGBClassifier, "lgbm": LGBMClassifier,
    "rf_pl": RandomForestClassifier, "et_pl": ExtraTreesClassifier, "xgb_pl": XGBClassifier, "lgbm_pl": LGBMClassifier,
    "mlp": TorchClassifier, "dnn": TorchClassifier, "cnn": TorchClassifier, "cnn_finn": TorchClassifier,
    "mlp_finn": TorchClassifier, "dnn_finn": TorchClassifier,
}
TORCH_MODELS = {"mlp", "dnn", "cnn", "cnn_finn", "mlp_finn", "dnn_finn"}


def smote_targets(y: np.ndarray, cap: int) -> dict:
    """Raise each minority class to min(majority, cap); classes already there are left alone."""
    counts = Counter(y)
    goal = min(max(counts.values()), cap)
    return {c: goal for c, n in counts.items() if n < goal}


def subsample(X: np.ndarray, y: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if len(y) <= n:
        return X, y
    X, _, y, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X, y


def build_clf(cfg: DictConfig, resample: str):
    params = OmegaConf.to_container(cfg.model_params[cfg.model], resolve=True)
    if cfg.model in TORCH_MODELS:
        return MODELS[cfg.model]({**params, "class_weight": resample == "class_weight"})
    cls = MODELS[cfg.model]
    if resample != "class_weight":
        return cls(**params)
    if issubclass(cls, XGBClassifier):
        return BalancedXGB(**params)
    if "class_weight" not in cls().get_params():
        raise ValueError(f"{cfg.model} has no class weights; resample=class_weight is not defined for it")
    return cls(**params, class_weight="balanced")


def build_pipeline(cfg: DictConfig, resample: str | None = None) -> Pipeline:
    """Samplers (subsample, SMOTE) act only in fit, so they only ever see the training fold.
    resample: smote | none | class_weight, default cfg.resample (leaky runs pass none: they oversample beforehand)."""
    resample = resample or cfg.get("resample", "smote")
    if resample not in RESAMPLE:
        raise ValueError(f"resample must be one of {RESAMPLE}, got {resample}")
    fs_cfg = {**OmegaConf.to_container(cfg.fs_params, resolve=True).get(cfg.fs, {}), "k": cfg.fs_k, "seed": cfg.seed}
    clf = build_clf(cfg, resample)
    n_sub = cfg.get("subsample", {}).get(cfg.model)
    steps = [("subsample", FunctionSampler(func=subsample, kw_args={"n": n_sub, "seed": cfg.seed}, validate=False))
             ] if n_sub else []
    # NN cells only; export code finds the step by its name "log1p"
    log1p = [("log1p", FunctionTransformer(signed_log1p, inverse_func=signed_expm1, check_inverse=False))
             ] if cfg.model in TORCH_MODELS else []
    # subsample after SMOTE: before it, SMOTE re-inflated the 30k rows to ~150k (2026-10-31 fix)
    return ValPipeline([
        *log1p,
        ("scale", StandardScaler()),
        ("smote", make_smote(cfg) if resample == "smote" else "passthrough"),
        *steps,
        ("fs", build_fs(cfg.fs, fs_cfg)),
        ("clf", clf),
    ])


def make_smote(cfg: DictConfig) -> SMOTE:
    return SMOTE(sampling_strategy=partial(smote_targets, cap=cfg.smote.max_per_class),
                 k_neighbors=cfg.smote.k_neighbors, random_state=cfg.seed)


def leaky_oversample(cfg: DictConfig, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deliberately wrong (leakage experiment only): SMOTE on all rows before the split, in the space the in-fold arm
    resamples in ([log1p ->] scaler, here fitted on all rows). Synthetic rows are mapped back to raw units so the
    folds then run the in-fold pipeline unchanged except SMOTE -> passthrough: SMOTE order is the only difference."""
    pipe = build_pipeline(cfg, "smote")
    pre = pipe[:[n for n, _ in pipe.steps].index("smote")]
    Xs = pre.fit_transform(X)
    Xr, yr = make_smote(cfg).fit_resample(Xs, y)
    assert np.array_equal(Xr[:len(y)], Xs), "imblearn must append the synthetic rows after the real ones"
    return np.vstack([X, pre.inverse_transform(Xr[len(y):]).astype(X.dtype)]), yr


def fit_fold0(cfg: DictConfig) -> tuple:
    """Refit a cell's pipeline on CV fold 0 (the same split run_cv uses).

    Returns (pipe, X, y, train_idx, test_idx, classes, feature_names).
    """
    seed_everything(cfg.seed)
    X, y, classes, feats = load_task(cfg.data.path, cfg.task, cfg.get("drop_window", True))
    tr, te = next(StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed).split(X, y))
    return build_pipeline(cfg).fit(X[tr], y[tr]), X, y, tr, te, classes, feats


def scores(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    """Per-class scores summing to 1, for ROC-AUC / PR-AUC."""
    if hasattr(pipe, "predict_proba"):
        p = np.asarray(pipe.predict_proba(X), np.float64)
        return p / p.sum(1, keepdims=True)  # float32 GaussianNB rows miss 1.0 by more than sklearn's tolerance
    # shortcut: SVM scores are softmaxed margins, not calibrated probabilities; rank metrics only,
    # switch to CalibratedClassifierCV if calibrated SVM probabilities are ever reported.
    d = pipe.decision_function(X)
    return softmax(np.c_[-d, d] if d.ndim == 1 else d, axis=1)
