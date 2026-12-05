"""L2-regularized multinomial logistic readout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class ConvexHead:
    scaler: StandardScaler
    classifier: LogisticRegression
    regularization_C: float

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        return self.classifier.predict_proba(self.scaler.transform(values))

    def loss_gradient_features(
        self, features: np.ndarray, labels: np.ndarray
    ) -> tuple[float, np.ndarray]:
        scaled = self.scaler.transform(np.asarray(features, dtype=np.float64))
        labels = np.asarray(labels, dtype=np.int64)
        probabilities = self.classifier.predict_proba(scaled)
        class_indices = np.searchsorted(self.classifier.classes_, labels)
        if np.any(class_indices >= len(self.classifier.classes_)) or not np.array_equal(
            self.classifier.classes_[class_indices], labels
        ):
            raise ValueError("Labels do not match the fitted classifier classes")
        rows = np.arange(len(labels))
        loss = float(
            -np.log(
                np.clip(probabilities[rows, class_indices], 1e-12, 1.0)
            ).mean()
        )
        if len(self.classifier.classes_) == 2 and self.classifier.coef_.shape[0] == 1:
            target_positive = (class_indices == 1).astype(np.float64)
            grad_scaled = (
                (probabilities[:, 1] - target_positive)[:, np.newaxis]
                * self.classifier.coef_[0]
            ) / len(labels)
        else:
            one_hot = np.zeros_like(probabilities)
            one_hot[rows, class_indices] = 1.0
            grad_scaled = (
                (probabilities - one_hot) @ self.classifier.coef_
            ) / len(labels)
        grad_features = grad_scaled / self.scaler.scale_[np.newaxis, :]
        return loss, grad_features

    def to_dict(self) -> dict[str, object]:
        return {
            "regularization_C": self.regularization_C,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "classifier_coef": self.classifier.coef_.tolist(),
            "classifier_intercept": self.classifier.intercept_.tolist(),
            "classes": self.classifier.classes_.astype(int).tolist(),
        }


def fit_convex_head(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    regularization_C: float = 1.0,
    seed: int = 42,
) -> ConvexHead:
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if features.ndim != 2 or labels.shape != (len(features),):
        raise ValueError("Features and labels have incompatible shapes")
    if not np.isfinite(features).all():
        raise ValueError("Readout features contain non-finite values")
    if regularization_C <= 0:
        raise ValueError("L2 regularization C must be positive")
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(
        C=regularization_C,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    classifier.fit(scaler.transform(features), labels)
    return ConvexHead(scaler, classifier, regularization_C)
