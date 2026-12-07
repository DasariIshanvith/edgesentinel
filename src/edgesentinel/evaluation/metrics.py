"""Evaluation metrics that matter for an IDS, not just accuracy."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

BENIGN_ID = 0  # class 0 is benign in both the binary and multiclass encodings


def detection_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Collapse any labelling to benign-vs-attack and report the alerting error rates.

    FPR: share of benign traffic that raised an alert.
    FNR: share of attack traffic that was called benign (missed).
    """
    t_attack, p_attack = y_true != BENIGN_ID, y_pred != BENIGN_ID
    benign, attack = (~t_attack).sum(), t_attack.sum()
    tp = int((t_attack & p_attack).sum())
    fp = int((~t_attack & p_attack).sum())
    fn = int((t_attack & ~p_attack).sum())
    return {
        "fpr": fp / benign if benign else float("nan"),
        "fnr": fn / attack if attack else float("nan"),
        "attack_precision": tp / (tp + fp) if tp + fp else float("nan"),
        "attack_recall": tp / attack if attack else float("nan"),
        "false_alerts": fp,
        "missed_attacks": fn,
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str],
             y_score: np.ndarray | None = None) -> dict:
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = s > 0  # macro averages only over classes that occur in the test set
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p[present].mean()),
        "macro_recall": float(r[present].mean()),
        "macro_f1": float(f[present].mean()),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        **detection_rates(y_true, y_pred),
    }
    if y_score is not None:
        # Probability of "attack" = 1 - P(benign); works for binary and multiclass scores.
        attack_score = 1.0 - y_score[:, BENIGN_ID]
        is_attack = (y_true != BENIGN_ID).astype(int)
        if 0 < is_attack.sum() < len(is_attack):
            out["roc_auc"] = float(roc_auc_score(is_attack, attack_score))
            out["pr_auc"] = float(average_precision_score(is_attack, attack_score))
    return out


def fpr_by_group(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict:
    """False-positive rate on benign traffic, per device."""
    out = {}
    for g in np.unique(groups):
        m = (groups == g) & (y_true == BENIGN_ID)
        if m.any():
            out[str(g)] = float((y_pred[m] != BENIGN_ID).mean())
    return out
