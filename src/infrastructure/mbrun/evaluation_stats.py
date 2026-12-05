"""Evaluation metrics and paired bootstrap utilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)


def classification_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> dict[str, object]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(labels):
        raise ValueError("Probability matrix does not match labels")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Invalid classification probabilities")
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    prediction = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, prediction, labels=np.arange(probabilities.shape[1]), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
        "cross_entropy": float(
            log_loss(labels, probabilities, labels=np.arange(probabilities.shape[1]))
        ),
        "per_class": [
            {
                "class_id": index,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in range(probabilities.shape[1])
        ],
        "confusion_matrix": confusion_matrix(
            labels, prediction, labels=np.arange(probabilities.shape[1])
        ).tolist(),
    }


def paired_bootstrap_difference(
    labels: np.ndarray,
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    *,
    metric: str = "balanced_accuracy",
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    a = np.asarray(probabilities_a, dtype=np.float64)
    b = np.asarray(probabilities_b, dtype=np.float64)
    if a.shape != b.shape or len(labels) != len(a):
        raise ValueError("Paired predictions must have identical shapes")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    values = []
    class_indices = [
        np.flatnonzero(labels == class_id)
        for class_id in np.unique(labels)
    ]
    for _ in range(n_resamples):
        indices = np.concatenate(
            [
                rng.choice(rows, size=len(rows), replace=True)
                for rows in class_indices
            ]
        )
        values.append(
            classification_metrics(labels[indices], b[indices])[metric]
            - classification_metrics(labels[indices], a[indices])[metric]
        )
    return {
        "mean_difference": float(np.mean(values)),
        "ci_2_5": float(np.quantile(values, 0.025)),
        "ci_97_5": float(np.quantile(values, 0.975)),
        "n_resamples": n_resamples,
    }
