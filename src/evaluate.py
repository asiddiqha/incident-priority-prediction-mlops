"""Imbalance-aware metrics and the validation-based decision threshold."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "flag_rate": round(float(y_pred.mean()), 4),
        "threshold": round(float(threshold), 4),
    }


def confusion(y_true, y_prob, threshold=0.5):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def choose_threshold(y_true, y_prob, min_recall=0.80):
    """Highest-precision threshold that still reaches `min_recall` on the given split.

    Call this on the validation split only. If no threshold reaches the recall target,
    fall back to the threshold that maximises F1.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]   # align with thresholds
    ok = recall >= min_recall
    if ok.any():
        best = np.argmax(np.where(ok, precision, -1))
        policy = f"max precision with recall >= {min_recall:.2f}"
    else:
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
        best = int(np.argmax(f1))
        policy = "max F1 (recall target unreachable)"
    return float(thresholds[best]), policy
