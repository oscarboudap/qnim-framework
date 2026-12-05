"""Evaluate the frozen Q8 HW V1 model and compare fixed classical baselines."""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    N_CLASSES,
    READOUT_BASES,
    _head_probabilities,
    _metrics,
    _pauli_features,
    _simulate_readout,
    build_measurement_circuits,
    counts_to_readout,
    load_train_only,
)
from scripts.train_qnim_q8_hw_v1 import (  # noqa: E402
    MODEL_ID,
    SEED,
    _array_sha256,
    _sha256_file,
    _transform,
)

DATASET_DIR = ROOT / "results" / "scaling_study" / "qnim_q1_6_dataset_v2_pca64"
MODEL_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "q8_first_hardware"
)
OUTPUT_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "q8_diagnostic_v1"
)
SHOTS = 128
INFERENCE_SEED = 20261127
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20261128
CHANCE_LEVEL = 1.0 / N_CLASSES


def _load_inputs() -> tuple[np.ndarray, ...]:
    X_train, y_train, train_integrity = load_train_only()
    dataset_manifest_path = DATASET_DIR / "dataset_manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_id") != "QNIM_Q1_6_DATASET_V2_PCA64":
        raise ValueError("Unexpected validation source dataset")
    if dataset_manifest.get("status") != "immutable_complete":
        raise ValueError("Validation source dataset is not immutable_complete")

    validation_arrays = {}
    for filename in ("X_val_raw.npy", "y_val.npy"):
        path = DATASET_DIR / filename
        expected = dataset_manifest.get("file_sha256", {}).get(filename)
        if expected is None or _sha256_file(path) != expected:
            raise ValueError(f"Validation integrity check failed for {filename}")
        validation_arrays[filename] = np.load(path, allow_pickle=False)

    X_validation = validation_arrays["X_val_raw.npy"]
    y_validation = validation_arrays["y_val.npy"].astype(np.int64, copy=False)
    if X_validation.shape != (650, 16384) or y_validation.shape != (650,):
        raise ValueError("Expected the complete 650-row validation split")
    if not np.isfinite(X_validation).all():
        raise ValueError("Validation contains non-finite raw features")
    if not np.array_equal(
        np.bincount(y_validation, minlength=N_CLASSES), [50] * N_CLASSES
    ):
        raise ValueError("Validation must contain exactly 50 examples per class")
    model_dataset = json.loads(
        (MODEL_DIR / "Q8_MODEL_MANIFEST.json").read_text(encoding="utf-8")
    )["dataset"]
    if train_integrity["train_file_sha256"] != model_dataset["train_file_sha256"]:
        raise ValueError("Frozen model was not built from these TRAIN file hashes")
    if (
        _sha256_file(dataset_manifest_path)
        != model_dataset["dataset_manifest_sha256"]
    ):
        raise ValueError("Dataset manifest differs from the frozen model source")
    if any(
        dataset_manifest["file_sha256"][name]
        != model_dataset["validation_file_sha256"][name]
        for name in ("X_val_raw.npy", "y_val.npy")
    ):
        raise ValueError("Validation file hashes differ from the frozen model source")
    return X_train, y_train, X_validation, y_validation, dataset_manifest


def _load_frozen_state() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    manifest_path = MODEL_DIR / "Q8_MODEL_MANIFEST.json"
    model_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if model_manifest.get("model_id") != MODEL_ID or not model_manifest.get("frozen"):
        raise ValueError("Expected the frozen QNIM_Q8_HW_V1 model")
    state_path = MODEL_DIR / model_manifest["model_state_file"]
    if _sha256_file(state_path) != model_manifest["model_state_sha256"]:
        raise ValueError("Frozen model state SHA-256 mismatch")
    with np.load(state_path, allow_pickle=False) as archive:
        state = {name: archive[name] for name in archive.files}
    if set(state) != set(model_manifest["component_sha256"]):
        raise ValueError("Frozen model component inventory mismatch")
    if any(
        _array_sha256(state[name]) != expected
        for name, expected in model_manifest["component_sha256"].items()
    ):
        raise ValueError("Frozen model component SHA-256 mismatch")
    return model_manifest, state


def _bootstrap_indices(
    labels: np.ndarray, replicates: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(labels == class_id) for class_id in range(N_CLASSES)]
    if any(len(indices) == 0 for indices in by_class):
        raise ValueError("Stratified bootstrap requires support for every class")
    return np.concatenate(
        [
            rng.choice(indices, size=(replicates, len(indices)), replace=True)
            for indices in by_class
        ],
        axis=1,
    )


def _bootstrap_metric_intervals(
    labels: np.ndarray, predictions: np.ndarray, samples: np.ndarray
) -> tuple[dict[str, list[float]], list[dict[str, list[float]]]]:
    overall_samples = np.empty((len(samples), 3), dtype=np.float64)
    class_samples = np.empty((len(samples), N_CLASSES, 3), dtype=np.float64)
    for row, indices in enumerate(samples):
        matrix = np.bincount(
            labels[indices] * N_CLASSES + predictions[indices],
            minlength=N_CLASSES * N_CLASSES,
        ).reshape(N_CLASSES, N_CLASSES)
        true_positive = np.diag(matrix).astype(np.float64)
        precision = np.divide(
            true_positive,
            matrix.sum(axis=0),
            out=np.zeros(N_CLASSES, dtype=np.float64),
            where=matrix.sum(axis=0) != 0,
        )
        recall = np.divide(
            true_positive,
            matrix.sum(axis=1),
            out=np.zeros(N_CLASSES, dtype=np.float64),
            where=matrix.sum(axis=1) != 0,
        )
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros(N_CLASSES, dtype=np.float64),
            where=(precision + recall) != 0,
        )
        overall_samples[row] = (
            true_positive.sum() / len(indices),
            recall.mean(),
            f1.mean(),
        )
        class_samples[row, :, 0] = precision
        class_samples[row, :, 1] = recall
        class_samples[row, :, 2] = f1

    def intervals(values: np.ndarray) -> list[float]:
        return [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ]

    overall = {
        name: intervals(overall_samples[:, index])
        for index, name in enumerate(("accuracy", "balanced_accuracy", "macro_f1"))
    }
    per_class = [
        {
            name: intervals(class_samples[:, class_id, metric_index])
            for metric_index, name in enumerate(("precision", "recall", "f1"))
        }
        for class_id in range(N_CLASSES)
    ]
    return overall, per_class


def _separation_score(
    features: np.ndarray, labels: np.ndarray
) -> dict[str, float | None]:
    values = np.asarray(features, dtype=np.float64)
    overall_mean = values.mean(axis=0)
    between = 0.0
    within = 0.0
    for class_id in range(N_CLASSES):
        class_values = values[labels == class_id]
        class_mean = class_values.mean(axis=0)
        between += len(class_values) * float(np.square(class_mean - overall_mean).sum())
        within += float(np.square(class_values - class_mean).sum())
    ratio = between / within if within > 0 else None
    return {
        "between_class_sum_squares": between,
        "within_class_sum_squares": within,
        "between_within_ratio": ratio,
        "between_fraction": between / (between + within) if between + within > 0 else 0.0,
    }


def _logits_and_probabilities(
    features: np.ndarray, state: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    hidden = np.maximum(0.0, features @ state["W1"].T + state["b1"])
    logits = hidden @ state["W2"].T + state["b2"]
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return logits, exp_logits / exp_logits.sum(axis=1, keepdims=True)


def _decoder_self_check() -> dict[str, Any]:
    bitstring_features = _pauli_features({"10000001": 1}, 8)
    expected_bitstring_features = np.array(
        [-1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1, 1, -1],
        dtype=np.float64,
    )
    ordered_features = counts_to_readout(
        {
            "Z": {"00000000": 1},
            "X": {"10000000": 1},
            "Y": {"00000001": 1},
        },
        8,
    )
    expected_ordered_features = np.concatenate(
        (
            np.ones(15),
            np.array([1] * 7 + [-1] + [1] * 6 + [-1], dtype=np.float64),
            np.array([-1] + [1] * 7 + [-1] + [1] * 6, dtype=np.float64),
        )
    )
    return {
        "passed": bool(
            np.array_equal(bitstring_features, expected_bitstring_features)
            and np.array_equal(ordered_features, expected_ordered_features)
        ),
        "expected_single_qubit_order": "q0..q7; q0 is the rightmost bit",
        "expected_neighbor_order": "(q0,q1)..(q6,q7)",
        "test_bitstring": "10000001",
        "basis_concatenation_order": ["Z", "X", "Y"],
    }


def _fit_classical_baselines(
    X_train: np.ndarray, y_train: np.ndarray, X_validation: np.ndarray
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    models = {
        "Dummy most_frequent": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=2000, solver="lbfgs", random_state=42
        ),
        "SVM RBF": SVC(C=1.0, gamma="scale", kernel="rbf"),
        "RFF + Logistic Regression": make_pipeline(
            RBFSampler(gamma=1.0 / X_train.shape[1], n_components=512, random_state=42),
            LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=42),
        ),
        "MLP (64)": MLPClassifier(
            hidden_layer_sizes=(64,),
            alpha=1e-4,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=500,
            random_state=42,
            early_stopping=False,
        ),
    }
    predictions: dict[str, np.ndarray] = {}
    warnings_report: list[dict[str, Any]] = []
    for name, model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X_train, y_train)
        warnings_report.extend(
            {"model": name, "warning": str(item.message)} for item in caught
        )
        predictions[name] = model.predict(X_validation).astype(np.int64)
    return predictions, warnings_report


def _csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_diagnostic() -> Path:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_DIR}")

    X_train, y_train, X_validation, y_validation, dataset_manifest = _load_inputs()
    model_manifest, state = _load_frozen_state()

    train_scaled, train_angles = _transform(
        X_train,
        state["pca_mean"],
        state["pca_components"],
        state["scaler_mean"],
        state["scaler_scale"],
    )
    validation_scaled, validation_angles = _transform(
        X_validation,
        state["pca_mean"],
        state["pca_components"],
        state["scaler_mean"],
        state["scaler_scale"],
    )

    previous_result = json.loads(
        (MODEL_DIR / "q8_local_validation.json").read_text(encoding="utf-8")
    )
    previous_indices = np.asarray(previous_result["validation_indices"], dtype=np.int64)
    previous_labels = np.asarray(previous_result["validation_labels"], dtype=np.int64)
    selected_scaled, selected_angles = _transform(
        X_validation[previous_indices],
        state["pca_mean"],
        state["pca_components"],
        state["scaler_mean"],
        state["scaler_scale"],
    )
    batch_rounding_scaled_delta = float(
        np.max(np.abs(selected_scaled - validation_scaled[previous_indices]))
    )
    batch_rounding_angles_delta = float(
        np.max(np.abs(selected_angles - validation_angles[previous_indices]))
    )
    preprocessing_checks = {
        "selected_validation_scaled_exact_hash_match": (
            _array_sha256(selected_scaled)
            == previous_result["validation_scaled_sha256"]
        ),
        "selected_validation_angles_exact_hash_match": (
            _array_sha256(selected_angles)
            == previous_result["validation_angles_sha256"]
        ),
        "all_validation_scaled_finite": bool(np.isfinite(validation_scaled).all()),
        "all_validation_angles_finite": bool(np.isfinite(validation_angles).all()),
        "train_scaled_finite": bool(np.isfinite(train_scaled).all()),
        "train_angles_finite": bool(np.isfinite(train_angles).all()),
    }

    simulator, circuit_info = build_measurement_circuits(8)
    quantum_features = _simulate_readout(
        simulator,
        circuit_info,
        validation_angles[:, :8],
        state["theta"],
        SHOTS,
        INFERENCE_SEED,
    )
    logits, probabilities = _logits_and_probabilities(quantum_features, state)
    qnim_predictions = probabilities.argmax(axis=1).astype(np.int64)

    previous_simulated_features = _simulate_readout(
        simulator,
        circuit_info,
        selected_angles[:, :8],
        state["theta"],
        SHOTS,
        200043,
    )
    previous_simulated_probabilities = _head_probabilities(
        previous_simulated_features,
        tuple(state[key] for key in ("W1", "b1", "W2", "b2")),
    )
    replay_hash_match = (
        _array_sha256(previous_simulated_features)
        == previous_result["features_sha256"]
    )
    replay_prediction_match = np.array_equal(
        previous_simulated_probabilities.argmax(axis=1),
        np.asarray(previous_result["predicted_labels"], dtype=np.int64),
    )
    replay_metrics = _metrics(previous_labels, previous_simulated_probabilities)
    bootstrap_65 = _bootstrap_indices(
        previous_labels, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED + 1
    )
    replay_intervals, _ = _bootstrap_metric_intervals(
        previous_labels,
        previous_simulated_probabilities.argmax(axis=1),
        bootstrap_65,
    )

    head_indices = np.sort(
        np.concatenate(
            [
                np.random.default_rng(SEED + class_id).choice(
                    np.flatnonzero(y_train == class_id), 40, replace=False
                )
                for class_id in range(N_CLASSES)
            ]
        )
    )
    initial_theta = np.random.default_rng(SEED + 1000).normal(
        0.0, 0.05, state["theta"].size
    )
    initial_theta_features = _simulate_readout(
        simulator,
        circuit_info,
        train_angles[head_indices, :8],
        initial_theta,
        SHOTS,
        SEED + 80000,
    )
    final_theta_features = _simulate_readout(
        simulator,
        circuit_info,
        train_angles[head_indices, :8],
        state["theta"],
        SHOTS,
        SEED + 80000,
    )
    frozen_head = tuple(state[key] for key in ("W1", "b1", "W2", "b2"))
    initial_theta_probabilities = _head_probabilities(
        initial_theta_features, frozen_head
    )
    final_theta_probabilities = _head_probabilities(final_theta_features, frozen_head)
    head_fit_labels = y_train[head_indices]
    initial_head_fit_metrics = _metrics(head_fit_labels, initial_theta_probabilities)
    final_head_fit_metrics = _metrics(head_fit_labels, final_theta_probabilities)
    feature_shift = final_theta_features - initial_theta_features
    frozen_head_theta_shift = {
        "head_fit_rows": int(len(head_indices)),
        "examples_per_class": 40,
        "initial_theta_matches_training_initialization": bool(
            np.array_equal(
                initial_theta,
                np.random.default_rng(SEED + 1000).normal(
                    0.0, 0.05, state["theta"].size
                ),
            )
        ),
        "initial_theta_head_fit_accuracy": initial_head_fit_metrics["accuracy"],
        "initial_theta_head_fit_balanced_accuracy": initial_head_fit_metrics[
            "balanced_accuracy"
        ],
        "final_theta_head_fit_accuracy": final_head_fit_metrics["accuracy"],
        "final_theta_head_fit_balanced_accuracy": final_head_fit_metrics[
            "balanced_accuracy"
        ],
        "mean_absolute_readout_feature_shift": float(np.mean(np.abs(feature_shift))),
        "max_absolute_readout_feature_shift": float(np.max(np.abs(feature_shift))),
        "initial_final_feature_correlation": (
            float(
                np.corrcoef(
                    initial_theta_features.ravel(), final_theta_features.ravel()
                )[0, 1]
            )
            if initial_theta_features.std() > 0 and final_theta_features.std() > 0
            else None
        ),
        "inference_only_no_parameters_updated": True,
    }

    bootstrap_650 = _bootstrap_indices(
        y_validation, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
    )
    qnim_intervals, qnim_class_intervals = _bootstrap_metric_intervals(
        y_validation, qnim_predictions, bootstrap_650
    )
    qnim_metrics = _metrics(y_validation, probabilities)

    baseline_predictions, baseline_warnings = _fit_classical_baselines(
        train_angles[:, :8], y_train, validation_angles[:, :8]
    )
    baseline_rows = []
    baseline_metrics = {}
    warning_by_model = {}
    for warning_item in baseline_warnings:
        warning_by_model.setdefault(warning_item["model"], []).append(
            warning_item["warning"]
        )
    for model_name, predictions in baseline_predictions.items():
        intervals, _ = _bootstrap_metric_intervals(
            y_validation, predictions, bootstrap_650
        )
        matrix = confusion_matrix(
            y_validation, predictions, labels=np.arange(N_CLASSES)
        )
        precision, recall, _, _ = precision_recall_fscore_support(
            y_validation,
            predictions,
            labels=np.arange(N_CLASSES),
            zero_division=0,
        )
        metrics = {
            "accuracy": float(accuracy_score(y_validation, predictions)),
            "balanced_accuracy": float(recall.mean()),
            "macro_f1": float(
                f1_score(y_validation, predictions, average="macro", zero_division=0)
            ),
            "prediction_counts": np.bincount(
                predictions, minlength=N_CLASSES
            ).astype(int).tolist(),
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "confusion_matrix": matrix.astype(int).tolist(),
            "confidence_intervals_95": intervals,
        }
        baseline_metrics[model_name] = metrics
        baseline_rows.append(
            {
                "model": model_name,
                "features": "frozen TRAIN-fit PCA8 -> StandardScaler -> pi*tanh(z/2)",
                "accuracy": metrics["accuracy"],
                "accuracy_ci95_low": intervals["accuracy"][0],
                "accuracy_ci95_high": intervals["accuracy"][1],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "balanced_accuracy_ci95_low": intervals["balanced_accuracy"][0],
                "balanced_accuracy_ci95_high": intervals["balanced_accuracy"][1],
                "macro_f1": metrics["macro_f1"],
                "macro_f1_ci95_low": intervals["macro_f1"][0],
                "macro_f1_ci95_high": intervals["macro_f1"][1],
                "fit_rows": int(len(y_train)),
                "validation_rows": int(len(y_validation)),
                "training_warnings": " | ".join(
                    warning_by_model.get(model_name, [])
                ),
            }
        )

    per_class_precision, per_class_recall, per_class_f1, support = (
        precision_recall_fscore_support(
            y_validation,
            qnim_predictions,
            labels=np.arange(N_CLASSES),
            zero_division=0,
        )
    )
    confusion = confusion_matrix(
        y_validation, qnim_predictions, labels=np.arange(N_CLASSES)
    )
    per_class_rows = [
        {
            "class_id": class_id,
            "support": int(support[class_id]),
            "precision": float(per_class_precision[class_id]),
            "precision_ci95_low": qnim_class_intervals[class_id]["precision"][0],
            "precision_ci95_high": qnim_class_intervals[class_id]["precision"][1],
            "recall": float(per_class_recall[class_id]),
            "recall_ci95_low": qnim_class_intervals[class_id]["recall"][0],
            "recall_ci95_high": qnim_class_intervals[class_id]["recall"][1],
            "f1": float(per_class_f1[class_id]),
            "f1_ci95_low": qnim_class_intervals[class_id]["f1"][0],
            "f1_ci95_high": qnim_class_intervals[class_id]["f1"][1],
        }
        for class_id in range(N_CLASSES)
    ]
    class_count_rows = [
        {
            "class_id": class_id,
            "predicted_count": int(np.sum(qnim_predictions == class_id)),
            "predicted_fraction": float(np.mean(qnim_predictions == class_id)),
            "true_count": int(np.sum(y_validation == class_id)),
        }
        for class_id in range(N_CLASSES)
    ]

    basis_features = {
        basis: quantum_features[:, index * 15 : (index + 1) * 15]
        for index, basis in enumerate(READOUT_BASES)
    }
    basis_diagnostics = {}
    for basis, values in basis_features.items():
        variances = values.var(axis=0)
        basis_diagnostics[basis] = {
            "feature_count": int(values.shape[1]),
            "mean_feature_variance": float(variances.mean()),
            "min_feature_variance": float(variances.min()),
            "max_feature_variance": float(variances.max()),
            "zero_variance_feature_count": int(np.sum(variances == 0)),
            "finite_value_count": int(np.isfinite(values).sum()),
        }
    basis_comparisons = {}
    for left_index, left in enumerate(READOUT_BASES):
        for right in READOUT_BASES[left_index + 1 :]:
            a, b = basis_features[left], basis_features[right]
            basis_comparisons[f"{left}_vs_{right}"] = {
                "exactly_identical": bool(np.array_equal(a, b)),
                "mean_absolute_difference": float(np.mean(np.abs(a - b))),
                "correlation": (
                    float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
                    if a.std() > 0 and b.std() > 0
                    else None
                ),
            }

    stage_features = {
        "raw validation": X_validation,
        "frozen PCA8": (X_validation - state["pca_mean"])
        @ state["pca_components"].T,
        "frozen standardized PCA8": validation_scaled,
        "angle encoding": validation_angles,
        "quantum readout (45 features)": quantum_features,
        "readout logits": logits,
        "softmax probabilities": probabilities,
    }
    separation = {
        stage: _separation_score(values, y_validation)
        for stage, values in stage_features.items()
    }
    separation_ratios = [
        (stage, values["between_within_ratio"])
        for stage, values in separation.items()
    ]
    largest_drop = None
    for (left, left_ratio), (right, right_ratio) in zip(
        separation_ratios, separation_ratios[1:]
    ):
        if (
            left_ratio is not None
            and right_ratio is not None
            and left_ratio > 0
            and np.isfinite(left_ratio)
            and np.isfinite(right_ratio)
        ):
            ratio = right_ratio / left_ratio
            if largest_drop is None or ratio < largest_drop["ratio"]:
                largest_drop = {
                    "from_stage": left,
                    "to_stage": right,
                    "ratio": float(ratio),
                }

    probability_histogram, probability_edges = np.histogram(
        probabilities.ravel(), bins=np.linspace(0.0, 1.0, 11)
    )
    max_probabilities = probabilities.max(axis=1)
    sorted_probabilities = np.sort(probabilities, axis=1)
    margins = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
    actual_feature_order = {
        "basis_order": list(READOUT_BASES),
        "features_per_basis": circuit_info["readout_features"] // len(READOUT_BASES),
        "within_basis_order": [
            "single-qubit expectations q0..q7",
            "adjacent-pair expectations (q0,q1)..(q6,q7)",
        ],
    }
    feature_order_matches = (
        actual_feature_order["basis_order"] == model_manifest["readout"]["bases_in_order"]
        and actual_feature_order["features_per_basis"]
        == model_manifest["readout"]["features_per_basis"]
        and actual_feature_order["within_basis_order"]
        == model_manifest["readout"]["feature_order_per_basis"]
    )
    decoder_check = _decoder_self_check()
    logits_by_class_variance = logits.var(axis=0)
    logits_by_sample_variance = logits.var(axis=1)
    quantum_feature_variances = quantum_features.var(axis=0)

    feature_diagnostics = {
        "model_id": MODEL_ID,
        "validation_rows": int(len(y_validation)),
        "examples_per_class": 50,
        "shots_per_basis_circuit": SHOTS,
        "inference_seed": INFERENCE_SEED,
        "test_accessed": False,
        "qpu_jobs_submitted": False,
        "input_preprocessing_checks": preprocessing_checks,
        "full_batch_vs_training_subset_max_absolute_delta": {
            "standardized_pca8": batch_rounding_scaled_delta,
            "angle_inputs": batch_rounding_angles_delta,
            "interpretation": (
                "Floating-point matrix-multiplication shape effect; exact saved "
                "hashes are checked using the same 65-row batch shape as training."
            ),
        },
        "previous_65_example_replay": {
            "feature_hash_matches_saved": bool(replay_hash_match),
            "predictions_match_saved": bool(replay_prediction_match),
            "balanced_accuracy": replay_metrics["balanced_accuracy"],
            "balanced_accuracy_ci95": replay_intervals["balanced_accuracy"],
            "saved_balanced_accuracy": previous_result["validation_metrics"][
                "balanced_accuracy"
            ],
        },
        "frozen_head_theta_shift": frozen_head_theta_shift,
        "single_class_prediction_collapse": bool(
            len(np.unique(qnim_predictions)) == 1
        ),
        "predicted_class_count": int(len(np.unique(qnim_predictions))),
        "classes_never_predicted": [
            int(class_id)
            for class_id in range(N_CLASSES)
            if not np.any(qnim_predictions == class_id)
        ],
        "logits": {
            "finite_value_count": int(np.isfinite(logits).sum()),
            "non_finite_value_count": int((~np.isfinite(logits)).sum()),
            "per_class_variance": logits_by_class_variance.tolist(),
            "per_sample_variance_mean": float(logits_by_sample_variance.mean()),
            "per_sample_variance_min": float(logits_by_sample_variance.min()),
            "per_sample_variance_max": float(logits_by_sample_variance.max()),
            "global_standard_deviation": float(logits.std()),
            "global_range": float(np.ptp(logits)),
            "constant": bool(np.ptp(logits) == 0),
            "near_constant_relative_1e-8": bool(
                logits.std() <= 1e-8 * max(1.0, float(np.max(np.abs(logits))))
            ),
        },
        "quantum_features": {
            "shape": list(quantum_features.shape),
            "finite_value_count": int(np.isfinite(quantum_features).sum()),
            "non_finite_value_count": int((~np.isfinite(quantum_features)).sum()),
            "global_variance": float(quantum_features.var()),
            "zero_variance_feature_count": int(
                np.sum(quantum_feature_variances == 0)
            ),
            "per_basis": basis_diagnostics,
            "basis_pair_comparisons": basis_comparisons,
            "feature_order_matches_frozen_manifest": bool(feature_order_matches),
            "feature_order_used": actual_feature_order,
        },
        "measurement_decoder": decoder_check,
        "class_separation_by_pipeline_stage": separation,
        "largest_measured_separation_drop": largest_drop,
        "probabilities": {
            "finite_value_count": int(np.isfinite(probabilities).sum()),
            "non_finite_value_count": int((~np.isfinite(probabilities)).sum()),
            "mean_probability": float(probabilities.mean()),
            "mean_max_probability": float(max_probabilities.mean()),
            "max_probability_quantiles": np.quantile(
                max_probabilities, [0.0, 0.25, 0.5, 0.75, 1.0]
            ).tolist(),
            "mean_top1_top2_margin": float(margins.mean()),
            "all_class_probabilities_histogram": {
                "bin_edges": probability_edges.tolist(),
                "counts": probability_histogram.astype(int).tolist(),
            },
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    _csv(
        OUTPUT_DIR / "Q8_CONFUSION_MATRIX.csv",
        ["true_class"] + [f"pred_{class_id}" for class_id in range(N_CLASSES)],
        [
            {"true_class": class_id, **{
                f"pred_{predicted}": int(confusion[class_id, predicted])
                for predicted in range(N_CLASSES)
            }}
            for class_id in range(N_CLASSES)
        ],
    )
    _csv(
        OUTPUT_DIR / "Q8_PER_CLASS_METRICS.csv",
        list(per_class_rows[0].keys()),
        per_class_rows,
    )
    _csv(
        OUTPUT_DIR / "Q8_PREDICTED_CLASS_COUNTS.csv",
        list(class_count_rows[0].keys()),
        class_count_rows,
    )
    _csv(
        OUTPUT_DIR / "Q8_CLASSICAL_BASELINES.csv",
        list(baseline_rows[0].keys()),
        baseline_rows,
    )
    (OUTPUT_DIR / "Q8_FEATURE_DIAGNOSTICS.json").write_text(
        json.dumps(feature_diagnostics, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )

    metrics_table = [
        "| Model | Balanced accuracy (95% CI) | Accuracy (95% CI) | Macro-F1 (95% CI) |",
        "|---|---:|---:|---:|",
        (
            f"| Frozen QNIM Q8 | {qnim_metrics['balanced_accuracy']:.4f} "
            f"({qnim_intervals['balanced_accuracy'][0]:.4f}, "
            f"{qnim_intervals['balanced_accuracy'][1]:.4f}) | "
            f"{qnim_metrics['accuracy']:.4f} "
            f"({qnim_intervals['accuracy'][0]:.4f}, "
            f"{qnim_intervals['accuracy'][1]:.4f}) | "
            f"{qnim_metrics['macro_f1']:.4f} "
            f"({qnim_intervals['macro_f1'][0]:.4f}, "
            f"{qnim_intervals['macro_f1'][1]:.4f}) |"
        ),
    ]
    for row in baseline_rows:
        metrics_table.append(
            f"| {row['model']} | {row['balanced_accuracy']:.4f} "
            f"({row['balanced_accuracy_ci95_low']:.4f}, "
            f"{row['balanced_accuracy_ci95_high']:.4f}) | "
            f"{row['accuracy']:.4f} "
            f"({row['accuracy_ci95_low']:.4f}, {row['accuracy_ci95_high']:.4f}) | "
            f"{row['macro_f1']:.4f} "
            f"({row['macro_f1_ci95_low']:.4f}, {row['macro_f1_ci95_high']:.4f}) |"
        )

    report = f"""# Q8 full validation report

## Scope and frozen state

- Model: `{MODEL_ID}`; state SHA-256: `{model_manifest['model_state_sha256']}`.
- Evaluation: all 650 validation examples, 50 per class; 128 shots in each of Z, X, Y.
- Preprocessing, theta, and readout/head were loaded from the frozen state. Nothing was fitted or updated for QNIM.
- The five classical baselines were fit only on the 2,600 TRAIN rows and evaluated once on the same validation rows. No validation tuning was performed.
- TEST was not accessed. No Runtime/Sampler call or QPU job was made.
- Quantum evaluation is local Aer MPS, not hardware.
- 95% confidence intervals use 1,000 stratified bootstrap replicates over validation examples; they are conditional on one 128-shot inference and do not include repeated-run shot noise.

## Overall metrics

Chance balanced accuracy for 13 equally represented classes is {CHANCE_LEVEL:.4%}.

{chr(10).join(metrics_table)}

Full confusion matrix, per-class metrics/CIs, and prediction counts are in the companion CSV files. The probability distribution and pipeline-stage diagnostics are in `Q8_FEATURE_DIAGNOSTICS.json`.

## Previous 65-row result

- Saved result: balanced accuracy {previous_result['validation_metrics']['balanced_accuracy']:.4%}.
- Replayed on the same 65 rows with the saved inference seed: balanced accuracy {replay_metrics['balanced_accuracy']:.4%}.
- Saved feature hash matched: `{replay_hash_match}`; saved predictions matched: `{replay_prediction_match}`.
- The full 650-row score is not a comparison on a different test set; the 65 rows are a subset of this same validation split.

## Data integrity

- Dataset: `{dataset_manifest['dataset_id']}`.
- Train file hashes matched the frozen model manifest; validation file hashes matched the dataset manifest.
- Exact saved 65-row preprocessing hashes: scaled=`{preprocessing_checks['selected_validation_scaled_exact_hash_match']}`, angles=`{preprocessing_checks['selected_validation_angles_exact_hash_match']}`.
- Full-matrix versus exact 65-row transform maximum deltas were {batch_rounding_scaled_delta:.3g} (scaled PCA) and {batch_rounding_angles_delta:.3g} (angles); the exact hash check uses the original 65-row matrix shape.
- Frozen PCA, scaler, theta, and readout were not changed.
"""
    (OUTPUT_DIR / "Q8_FULL_VALIDATION_REPORT.md").write_text(report, encoding="utf-8")

    chance_in_ci = (
        qnim_intervals["balanced_accuracy"][0]
        <= CHANCE_LEVEL
        <= qnim_intervals["balanced_accuracy"][1]
    )
    best_baseline = max(
        baseline_rows, key=lambda row: row["balanced_accuracy"]
    )
    all_baselines_include_chance = all(
        row["balanced_accuracy_ci95_low"] <= CHANCE_LEVEL
        <= row["balanced_accuracy_ci95_high"]
        for row in baseline_rows
    )
    if chance_in_ci:
        next_step = (
            "NO-GO for a classification QPU campaign: the frozen QNIM 95% "
            "stratified-bootstrap interval includes chance. Preserve this model; "
            "do not spend QPU quota on the 650-example classification campaign."
        )
    else:
        next_step = (
            "The frozen QNIM interval excludes chance. Keep every model parameter "
            "frozen, obtain the current Marrakesh Target/calibration snapshot, "
            "transpile and re-budget, then request explicit authorization before "
            "any QPU job."
        )
    if all_baselines_include_chance:
        cause = (
            "All five classical baseline intervals include chance on the same "
            "frozen PCA8/Scaler/angle inputs. This places the observed failure at "
            "or before the eight-dimensional input representation; it does not "
            "isolate the quantum circuit as the cause."
        )
    elif (
        best_baseline["balanced_accuracy_ci95_low"] > CHANCE_LEVEL
        and chance_in_ci
    ):
        cause = (
            f"The best classical baseline ({best_baseline['model']}) has a "
            "95% interval above chance on the same eight input angles, while "
            "the QNIM interval includes chance. The first measured loss is after "
            "angle encoding, in quantum readout features and/or the frozen head. "
        )
        if (
            initial_head_fit_metrics["balanced_accuracy"]
            > final_head_fit_metrics["balanced_accuracy"]
        ):
            cause += (
                "On the exact 520 TRAIN rows used to fit the MLP, the same frozen "
                "head scores better at its initial theta than after the subsequent "
                "SPSA theta updates. This directly supports readout/feature drift "
                "from optimizing theta while leaving the head frozen."
            )
        else:
            cause += (
                "The frozen head does not improve at its original theta versus "
                "final theta on its 520 TRAIN fit rows; the readout fit itself is "
                "the first measured weakness, rather than a collapse of the "
                "eight-dimensional classical input."
            )
    else:
        cause = (
            "The baseline comparison is mixed; use the measured stage-wise "
            "between/within-class ratios in Q8_FEATURE_DIAGNOSTICS.json to locate "
            "the largest reduction. Do not attribute causality beyond those "
            "observed boundaries."
        )
    if (
        initial_head_fit_metrics["balanced_accuracy"]
        > final_head_fit_metrics["balanced_accuracy"]
    ):
        correction = (
            "For a separately versioned future model, keep the current checkpoint "
            "immutable and optimize theta and the readout together, or refit the "
            "readout on TRAIN after theta is frozen. Compare both using a TRAIN-only "
            "holdout before any validation or QPU use; do not apply either change "
            "to this frozen model."
        )
    else:
        correction = (
            "For a separately versioned future model, keep the current checkpoint "
            "immutable and fit the readout against the final frozen-theta "
            "measurement features using TRAIN only. Add a TRAIN-only holdout to "
            "select the readout protocol before validation or QPU use."
        )
    diagnosis = f"""# Q8 pipeline diagnosis

## Measured collapse checks

- Predicted one class only: **{feature_diagnostics['single_class_prediction_collapse']}**.
- Predicted classes: {feature_diagnostics['predicted_class_count']}/13.
- Never predicted: {feature_diagnostics['classes_never_predicted']}.
- Logits: standard deviation {feature_diagnostics['logits']['global_standard_deviation']:.6g}; mean per-example variance {feature_diagnostics['logits']['per_sample_variance_mean']:.6g}; non-finite values {feature_diagnostics['logits']['non_finite_value_count']}.
- Quantum readout: global variance {feature_diagnostics['quantum_features']['global_variance']:.6g}; non-finite values {feature_diagnostics['quantum_features']['non_finite_value_count']}; zero-variance features {feature_diagnostics['quantum_features']['zero_variance_feature_count']}/45.
- Z/X/Y pairwise differences and per-basis variance are reported in `Q8_FEATURE_DIAGNOSTICS.json`.
- Feature order matches frozen manifest: **{feature_order_matches}**.
- Synthetic bitstring decoder check: **{decoder_check['passed']}**.
- Exact selected-row preprocessing hash checks: `{preprocessing_checks}`.
- Full-batch transform rounding deltas versus the original 65-row batch: scaled `{batch_rounding_scaled_delta:.3g}`, angles `{batch_rounding_angles_delta:.3g}`.
- Frozen-head theta-shift diagnostic on its 520 TRAIN fit rows: initial-theta accuracy {initial_head_fit_metrics['accuracy']:.4f}, final-theta accuracy {final_head_fit_metrics['accuracy']:.4f}; mean absolute readout feature shift {frozen_head_theta_shift['mean_absolute_readout_feature_shift']:.4f}.
- Largest between/within-class separation drop: `{largest_drop}`.

## First measured failure boundary

{cause}

These are validation diagnostics, not a causal proof. The first transition with the largest measured drop is recorded numerically in the JSON file. The result is not used to modify or refit this model.
"""
    (OUTPUT_DIR / "Q8_PIPELINE_DIAGNOSIS.md").write_text(
        diagnosis, encoding="utf-8"
    )
    next_report = f"""# Q8 next experiment

## Decision

{next_step}

## Evidence

- QNIM validation balanced accuracy: {qnim_metrics['balanced_accuracy']:.4%}; 95% stratified-bootstrap CI: [{qnim_intervals['balanced_accuracy'][0]:.4%}, {qnim_intervals['balanced_accuracy'][1]:.4%}].
- Chance level: {CHANCE_LEVEL:.4%}; interval includes chance: {chance_in_ci}.
- Best classic baseline: `{best_baseline['model']}`, balanced accuracy {best_baseline['balanced_accuracy']:.4%}, 95% CI [{best_baseline['balanced_accuracy_ci95_low']:.4%}, {best_baseline['balanced_accuracy_ci95_high']:.4%}].
- Diagnosis boundary: `{largest_drop}`.
- The frozen model hash remains `{model_manifest['model_state_sha256']}`.
- Concrete correction to test only in a new model version: {correction}

## Hardware gate

The supplied IBM preflight is dated 2026-11-21 and lacks per-qubit/per-edge calibrations and instruction durations. Run `scripts/export_ibm_marrakesh_snapshot.py` locally from the authorized IBM environment to export a fresh sanitized Target/coupling/calibration snapshot. No jobs are submitted by that exporter. Physical transpilation and cost estimation remain blocked until the snapshot is available. If a hardware campaign is eventually justified, compute its workload as 650 × 3 bases × 128 shots = 249,600 shots (1,950 circuit instances) before requesting authorization; this is a shot count, not a duration or quota estimate.

No model was retrained or modified. TEST was not accessed. No IBM credentials were accessed here and no QPU job was sent.
"""
    (OUTPUT_DIR / "Q8_NEXT_EXPERIMENT.md").write_text(
        next_report, encoding="utf-8"
    )
    return OUTPUT_DIR


if __name__ == "__main__":
    print(f"Q8 diagnostic artifacts written to {run_diagnostic()}")
