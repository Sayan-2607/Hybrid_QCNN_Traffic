"""
metrics.py
==========
Evaluation metrics for traffic sign classification.
"""

import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import (
    accuracy_score, top_k_accuracy_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)


class AverageMeter:
    """Tracks running average for metrics."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def compute_metrics(preds: np.ndarray, labels: np.ndarray,
                    num_classes: int = 43,
                    probs: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.

    Args:
        preds: Predicted class indices [N]
        labels: True class indices [N]
        num_classes: Number of classes
        probs: Class probabilities [N, C] (for top-k, AUC)

    Returns:
        Dictionary of metric values
    """
    metrics = {}

    # Top-1 Accuracy
    metrics["accuracy"] = float(accuracy_score(labels, preds))

    # Top-5 Accuracy (requires probs)
    if probs is not None and probs.ndim == 2:
        try:
            metrics["top5_accuracy"] = float(
                top_k_accuracy_score(labels, probs, k=5)
            )
        except Exception:
            metrics["top5_accuracy"] = 0.0

    # F1 Score (macro)
    metrics["f1_macro"] = float(
        f1_score(labels, preds, average="macro", zero_division=0)
    )

    # F1 Score (weighted)
    metrics["f1_weighted"] = float(
        f1_score(labels, preds, average="weighted", zero_division=0)
    )

    # Per-class accuracy
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    per_class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-10)
    metrics["mean_per_class_accuracy"] = float(per_class_acc.mean())
    metrics["min_per_class_accuracy"] = float(per_class_acc.min())

    return metrics


def compute_per_class_metrics(preds: np.ndarray, labels: np.ndarray,
                               class_names: Optional[dict] = None,
                               num_classes: int = 43) -> dict:
    """Per-class precision, recall, F1."""
    report = classification_report(
        labels, preds,
        labels=list(range(num_classes)),
        target_names=[class_names[i] if class_names else f"Class {i}"
                      for i in range(num_classes)],
        output_dict=True,
        zero_division=0
    )
    return report
