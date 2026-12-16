"""Classification metrics. Binary P/R/F1 are for the Attack class; multi-class ones are macro."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

BENIGN = ("Benign", "BenignTraffic")  # class name at 2 / 8 classes, at 34 classes
FPR_TARGETS = {"1pct": 0.01, "01pct": 0.001}


def benign_index(classes: list[str]) -> int:
    return next(i for i, c in enumerate(classes) if c in BENIGN)


def evaluate(y: np.ndarray, pred: np.ndarray, score: np.ndarray, classes: list[str]) -> tuple[dict, np.ndarray]:
    n_classes = len(classes)
    avg = "binary" if n_classes == 2 else "macro"
    labels = np.arange(n_classes)
    cm = confusion_matrix(y, pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_class = np.diag(cm) / cm.sum(1)  # NaN for a class absent from y
    b = benign_index(classes)
    m = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average=avg, zero_division=0),
        "recall": recall_score(y, pred, average=avg, zero_division=0),
        "f1": f1_score(y, pred, average=avg, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "benign_recall": per_class[b],
        "benign_fpr": 1 - per_class[b],  # share of benign windows raised as any attack (false-alarm rate)
        **{f"recall_{c}": r for c, r in zip(classes, per_class)},
    }
    if n_classes == 2:
        m["roc_auc"] = roc_auc_score(y, score[:, 1])
        m["pr_auc"] = average_precision_score(y, score[:, 1])
    else:
        m["roc_auc"] = roc_auc_score(y, score, multi_class="ovr", average="macro", labels=labels)
        m["pr_auc"] = average_precision_score(label_binarize(y, classes=labels), score, average="macro")
    return m, cm


def fpr_threshold(benign_scores: np.ndarray, fpr: float) -> float:
    """Smallest threshold t with share(benign score > t) <= fpr; alerts are score > t."""
    s = np.sort(benign_scores)
    k = max(0, int(np.ceil(round((1 - fpr) * len(s), 9))) - 1)
    return float(s[k])


def tpr_at_fpr(y_val: np.ndarray, s_val: np.ndarray, y_test: np.ndarray, s_test: np.ndarray) -> dict:
    """Binary (1 = Attack): thresholds picked on the validation rows only, then TPR and the realised FPR on test.
    NaN when the validation split has fewer than 10 / fpr benign rows (under 10 benign rows above the threshold)."""
    nb = int((y_val == 0).sum())
    out: dict = {"n_val_benign": nb}
    for name, f in FPR_TARGETS.items():
        if nb < 10 / f:
            out |= {f"tpr_at_fpr{name}": np.nan, f"fpr_test_at_fpr{name}": np.nan}
            continue
        alert = s_test > fpr_threshold(s_val[y_val == 0], f)
        out |= {f"tpr_at_fpr{name}": alert[y_test == 1].mean(), f"fpr_test_at_fpr{name}": alert[y_test == 0].mean()}
    return out
