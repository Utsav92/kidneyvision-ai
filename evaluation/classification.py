import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from models.uncertainty import calibration_stats


def binary_report(y, p, threshold, n_boot=2000, seed=0):
    """Positive class = malignant. Threshold must come from training/validation data."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    pred = (p >= threshold).astype(int)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            boots.append(roc_auc_score(y[i], p[i]))
    fpr, tpr, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    cal = calibration_stats(np.stack([1 - p, p], 1), y, bins=5)
    return dict(n=len(y), n_malignant=int(y.sum()), n_benign=int((1 - y).sum()), threshold=float(threshold),
                auroc=float(roc_auc_score(y, p)), auroc_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                auprc=float(average_precision_score(y, p)), accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)), sensitivity=float(recall_score(y, pred)),
                specificity=float(recall_score(y, pred, pos_label=0)), macro_f1=float(f1_score(y, pred, average="macro")),
                ece=cal["ece"], brier=float(np.mean((p - y) ** 2)), reliability=cal["reliability"],
                confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
                roc=[fpr.tolist(), tpr.tolist()], pr=[rc.tolist(), pr.tolist()])


def youden_threshold(y, p):
    fpr, tpr, th = roc_curve(y, p)
    return float(th[np.argmax(tpr - fpr)])
