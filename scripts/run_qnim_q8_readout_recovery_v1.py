"""Compare frozen initial/trained Q8 theta with newly CV-selected readouts."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import qiskit
import qiskit_aer
import sklearn
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    N_CLASSES,
    READOUT_BASES,
    _head_probabilities,
    _simulate_readout,
    build_measurement_circuits,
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
    / "q8_readout_recovery_v1"
)
SHOTS = 128
TRAIN_FEATURE_SEED = 20261129
VALIDATION_FEATURE_SEED = 20261127
CV_SEED = 20261128
CV_FOLDS = 5
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261130
READOUT_HIDDEN_SIZE = 6
CHANCE_LEVEL = 1.0 / N_CLASSES


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_data_and_model() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    X_train, y_train, train_integrity = load_train_only()
    dataset_manifest_path = DATASET_DIR / "dataset_manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_id") != "QNIM_Q1_6_DATASET_V2_PCA64":
        raise ValueError("Unexpected dataset identifier")
    if dataset_manifest.get("status") != "immutable_complete":
        raise ValueError("Dataset is not marked immutable_complete")

    val_arrays = {}
    for filename in ("X_val_raw.npy", "y_val.npy"):
        path = DATASET_DIR / filename
        expected = dataset_manifest.get("file_sha256", {}).get(filename)
        if expected is None or _sha256_file(path) != expected:
            raise ValueError(f"Validation integrity check failed for {filename}")
        val_arrays[filename] = np.load(path, allow_pickle=False)
    X_validation = val_arrays["X_val_raw.npy"]
    y_validation = val_arrays["y_val.npy"].astype(np.int64, copy=False)

    model_manifest = json.loads(
        (MODEL_DIR / "Q8_MODEL_MANIFEST.json").read_text(encoding="utf-8")
    )
    if model_manifest.get("model_id") != MODEL_ID or not model_manifest.get("frozen"):
        raise ValueError("Expected the frozen QNIM_Q8_HW_V1 model")
    source = model_manifest["dataset"]
    if train_integrity["train_file_sha256"] != source["train_file_sha256"]:
        raise ValueError("TRAIN hashes differ from the frozen model source")
    if _sha256_file(dataset_manifest_path) != source["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest differs from the frozen model source")
    if any(
        dataset_manifest["file_sha256"][name] != source["validation_file_sha256"][name]
        for name in ("X_val_raw.npy", "y_val.npy")
    ):
        raise ValueError("Validation hashes differ from the frozen model source")

    state_path = MODEL_DIR / model_manifest["model_state_file"]
    if _sha256_file(state_path) != model_manifest["model_state_sha256"]:
        raise ValueError("Frozen model state hash mismatch")
    with np.load(state_path, allow_pickle=False) as archive:
        state = {name: archive[name] for name in archive.files}
    if any(
        _array_sha256(state[name]) != expected
        for name, expected in model_manifest["component_sha256"].items()
    ):
        raise ValueError("Frozen model component hash mismatch")

    if (
        X_train.shape != (2600, 16384)
        or y_train.shape != (2600,)
        or X_validation.shape != (650, 16384)
        or y_validation.shape != (650,)
    ):
        raise ValueError("Unexpected TRAIN or validation dimensions")
    if not np.isfinite(X_train).all() or not np.isfinite(X_validation).all():
        raise ValueError("TRAIN or validation contains non-finite raw features")
    if not np.array_equal(
        np.bincount(y_train, minlength=N_CLASSES), [200] * N_CLASSES
    ):
        raise ValueError("Expected 200 TRAIN examples per class")
    if not np.array_equal(
        np.bincount(y_validation, minlength=N_CLASSES), [50] * N_CLASSES
    ):
        raise ValueError("Expected 50 validation examples per class")
    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        dataset_manifest,
        state,
        model_manifest,
    )


def _stratified_bootstrap_indices(
    labels: np.ndarray, replicates: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    class_rows = [
        np.flatnonzero(labels == class_id) for class_id in range(N_CLASSES)
    ]
    if any(len(rows) == 0 for rows in class_rows):
        raise ValueError("Every class must be represented for stratified bootstrap")
    return np.concatenate(
        [
            rng.choice(rows, size=(replicates, len(rows)), replace=True)
            for rows in class_rows
        ],
        axis=1,
    )


def _prediction_metrics(
    labels: np.ndarray, predictions: np.ndarray
) -> dict[str, Any]:
    precision, recall, f1_by_class, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(N_CLASSES),
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=np.arange(N_CLASSES))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "confusion_matrix": matrix.astype(int).tolist(),
        "per_class": [
            {
                "class_id": class_id,
                "support": int(support[class_id]),
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(f1_by_class[class_id]),
            }
            for class_id in range(N_CLASSES)
        ],
        "prediction_counts": np.bincount(
            predictions, minlength=N_CLASSES
        ).astype(int).tolist(),
    }


def _bootstrap_metric_values(
    labels: np.ndarray, predictions: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    scores = np.empty((len(indices), 3), dtype=np.float64)
    for row, sample in enumerate(indices):
        matrix = np.bincount(
            labels[sample] * N_CLASSES + predictions[sample],
            minlength=N_CLASSES * N_CLASSES,
        ).reshape(N_CLASSES, N_CLASSES)
        true_positive = np.diag(matrix).astype(np.float64)
        recall = np.divide(
            true_positive,
            matrix.sum(axis=1),
            out=np.zeros(N_CLASSES),
            where=matrix.sum(axis=1) > 0,
        )
        precision = np.divide(
            true_positive,
            matrix.sum(axis=0),
            out=np.zeros(N_CLASSES),
            where=matrix.sum(axis=0) > 0,
        )
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros(N_CLASSES),
            where=(precision + recall) > 0,
        )
        scores[row] = (
            true_positive.sum() / len(sample),
            recall.mean(),
            f1.mean(),
        )
    return scores


def _bootstrap_per_class_values(
    labels: np.ndarray, predictions: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    values = np.empty((len(indices), N_CLASSES, 3), dtype=np.float64)
    for row, sample in enumerate(indices):
        matrix = np.bincount(
            labels[sample] * N_CLASSES + predictions[sample],
            minlength=N_CLASSES * N_CLASSES,
        ).reshape(N_CLASSES, N_CLASSES)
        true_positive = np.diag(matrix).astype(np.float64)
        precision = np.divide(
            true_positive,
            matrix.sum(axis=0),
            out=np.zeros(N_CLASSES),
            where=matrix.sum(axis=0) > 0,
        )
        recall = np.divide(
            true_positive,
            matrix.sum(axis=1),
            out=np.zeros(N_CLASSES),
            where=matrix.sum(axis=1) > 0,
        )
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros(N_CLASSES),
            where=(precision + recall) > 0,
        )
        values[row] = np.column_stack((precision, recall, f1))
    return values


def _metric_intervals(samples: np.ndarray) -> dict[str, list[float]]:
    return {
        name: [
            float(np.quantile(samples[:, index], 0.025)),
            float(np.quantile(samples[:, index], 0.975)),
        ]
        for index, name in enumerate(("accuracy", "balanced_accuracy", "macro_f1"))
    }


def _paired_difference(
    labels: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    bootstrap_indices: np.ndarray,
) -> dict[str, Any]:
    left_metrics = _prediction_metrics(labels, left)
    right_metrics = _prediction_metrics(labels, right)
    differences = _bootstrap_metric_values(
        labels, left, bootstrap_indices
    ) - _bootstrap_metric_values(labels, right, bootstrap_indices)
    point = {
        metric: left_metrics[metric] - right_metrics[metric]
        for metric in ("accuracy", "balanced_accuracy", "macro_f1")
    }
    return {
        **point,
        "confidence_intervals_95": _metric_intervals(differences),
        "direction": "left minus right; paired by the same stratified resampled rows",
    }


def _grid_search(
    estimator: Any,
    param_grid: dict[str, list[Any]],
    features: np.ndarray,
    labels: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[GridSearchCV, list[dict[str, Any]], list[str]]:
    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="balanced_accuracy",
        cv=cv_splits,
        n_jobs=1,
        refit=True,
        return_train_score=True,
        error_score="raise",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(features, labels)
    cv_rows = [
        {
            "params": _jsonable(search.cv_results_["params"][index]),
            "mean_train_balanced_accuracy": float(
                search.cv_results_["mean_train_score"][index]
            ),
            "mean_cv_balanced_accuracy": float(
                search.cv_results_["mean_test_score"][index]
            ),
            "std_cv_balanced_accuracy": float(
                search.cv_results_["std_test_score"][index]
            ),
            "rank": int(search.cv_results_["rank_test_score"][index]),
        }
        for index in range(len(search.cv_results_["params"]))
    ]
    return search, cv_rows, [str(item.message) for item in caught]


def _fit_new_readouts(
    features: dict[str, np.ndarray],
    labels: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, GridSearchCV], dict[str, Any]]:
    base = MLPClassifier(
        hidden_layer_sizes=(READOUT_HIDDEN_SIZE,),
        activation="relu",
        solver="adam",
        batch_size=64,
        max_iter=1000,
        random_state=42,
        early_stopping=False,
    )
    grid = {
        "alpha": [1e-4, 1e-2],
        "learning_rate_init": [1e-3, 1e-2],
    }
    searches = {}
    cv_report = {}
    for key in ("initial", "trained"):
        search, rows, caught = _grid_search(
            base, grid, features[key], labels, cv_splits
        )
        searches[key] = search
        cv_report[key] = {
            "best_params": _jsonable(search.best_params_),
            "best_cv_balanced_accuracy": float(search.best_score_),
            "candidate_scores": rows,
            "fit_warnings": caught,
        }
    return searches, cv_report


def _fit_classical_controls(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, GridSearchCV], dict[str, Any]]:
    controls = {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=3000, solver="lbfgs", random_state=42
            ),
            {"C": [0.1, 1.0, 10.0]},
        ),
        "RFF + Logistic": (
            Pipeline(
                [
                    ("rff", RBFSampler(n_components=512, random_state=42)),
                    (
                        "lr",
                        LogisticRegression(
                            max_iter=3000, solver="lbfgs", random_state=42
                        ),
                    ),
                ]
            ),
            {
                "rff__gamma": [0.0625, 0.125, 0.25],
                "lr__C": [0.1, 1.0, 10.0],
            },
        ),
        "SVM RBF": (
            SVC(kernel="rbf"),
            {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.125]},
        ),
        "MLP (64)": (
            MLPClassifier(
                hidden_layer_sizes=(64,),
                activation="relu",
                solver="adam",
                batch_size=64,
                max_iter=1000,
                random_state=42,
                early_stopping=False,
            ),
            {
                "alpha": [1e-4, 1e-2],
                "learning_rate_init": [1e-3, 1e-2],
            },
        ),
    }
    searches = {}
    cv_report = {}
    for name, (estimator, grid) in controls.items():
        search, rows, caught = _grid_search(
            estimator, grid, X_train, y_train, cv_splits
        )
        searches[name] = search
        cv_report[name] = {
            "best_params": _jsonable(search.best_params_),
            "best_cv_balanced_accuracy": float(search.best_score_),
            "candidate_scores": rows,
            "fit_warnings": caught,
        }
    return searches, cv_report


def _csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_readout_arrays(path: Path, searches: dict[str, GridSearchCV]) -> str:
    arrays = {}
    for key in ("initial", "trained"):
        model = searches[key].best_estimator_
        for index, value in enumerate(model.coefs_):
            arrays[f"{key}_coefs_{index}"] = value
        for index, value in enumerate(model.intercepts_):
            arrays[f"{key}_intercepts_{index}"] = value
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return _sha256_file(path)


def _write_svg(path: Path, entries: list[dict[str, Any]]) -> None:
    width, height = 1080, 620
    left, top, chart_width, chart_height = 100, 70, 920, 400
    ymax = max(
        entry["ci_high"]
        for entry in entries
    )
    ymax = min(1.0, max(0.2, ymax * 1.15))
    colors = ["#2368a0", "#ca5b38", "#777777", "#38936b", "#8057a4", "#d39b27"]
    slot = chart_width / len(entries)
    bar_width = min(70, slot * 0.54)

    def y(value: float) -> float:
        return top + chart_height * (1.0 - value / ymax)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="540" y="32" text-anchor="middle" font-family="Arial" font-size="21">Q8 readout recovery: validation balanced accuracy</text>',
    ]
    for tick in np.linspace(0.0, ymax, 6):
        tick_y = y(float(tick))
        parts.append(
            f'<line x1="{left}" y1="{tick_y:.1f}" x2="{left + chart_width}" y2="{tick_y:.1f}" stroke="#dddddd"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{tick_y + 5:.1f}" text-anchor="end" font-family="Arial" font-size="13">{tick:.0%}</text>'
        )
    chance_y = y(CHANCE_LEVEL)
    parts.extend(
        [
            f'<line x1="{left}" y1="{chance_y:.1f}" x2="{left + chart_width}" y2="{chance_y:.1f}" stroke="#333333" stroke-dasharray="7 5"/>',
            f'<text x="{left + chart_width - 3}" y="{chance_y - 6:.1f}" text-anchor="end" font-family="Arial" font-size="12">13-class chance</text>',
        ]
    )
    for index, entry in enumerate(entries):
        center = left + slot * (index + 0.5)
        top_y = y(entry["value"])
        bottom_y = y(0.0)
        parts.append(
            f'<rect x="{center - bar_width / 2:.1f}" y="{top_y:.1f}" width="{bar_width:.1f}" height="{bottom_y - top_y:.1f}" fill="{colors[index % len(colors)]}"/>'
        )
        low_y, high_y = y(entry["ci_low"]), y(entry["ci_high"])
        parts.extend(
            [
                f'<line x1="{center:.1f}" y1="{high_y:.1f}" x2="{center:.1f}" y2="{low_y:.1f}" stroke="#111111" stroke-width="2"/>',
                f'<line x1="{center - 8:.1f}" y1="{high_y:.1f}" x2="{center + 8:.1f}" y2="{high_y:.1f}" stroke="#111111" stroke-width="2"/>',
                f'<line x1="{center - 8:.1f}" y1="{low_y:.1f}" x2="{center + 8:.1f}" y2="{low_y:.1f}" stroke="#111111" stroke-width="2"/>',
                f'<text x="{center:.1f}" y="{bottom_y + 24:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{html.escape(entry["label"])}</text>',
                f'<text x="{center:.1f}" y="{top_y - 8:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{entry["value"]:.1%}</text>',
            ]
        )
    parts.extend(
        [
            f'<line x1="{left}" y1="{top + chart_height}" x2="{left + chart_width}" y2="{top + chart_height}" stroke="#222222"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_height}" stroke="#222222"/>',
            f'<text x="28" y="{top + chart_height / 2}" transform="rotate(-90 28 {top + chart_height / 2})" text-anchor="middle" font-family="Arial" font-size="14">Balanced accuracy (95% stratified-bootstrap CI)</text>',
            '<text x="540" y="585" text-anchor="middle" font-family="Arial" font-size="12">All models share the same 650 validation examples; controls use identical TRAIN CV folds.</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def run_experiment() -> Path:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_DIR}")

    (
        X_train_raw,
        y_train,
        X_validation_raw,
        y_validation,
        dataset_manifest,
        state,
        model_manifest,
    ) = _load_data_and_model()
    original_model_hash = model_manifest["model_state_sha256"]

    _, X_train_angles = _transform(
        X_train_raw,
        state["pca_mean"],
        state["pca_components"],
        state["scaler_mean"],
        state["scaler_scale"],
    )
    _, X_validation_angles = _transform(
        X_validation_raw,
        state["pca_mean"],
        state["pca_components"],
        state["scaler_mean"],
        state["scaler_scale"],
    )
    X_train_angles = X_train_angles[:, :8]
    X_validation_angles = X_validation_angles[:, :8]
    if not np.isfinite(X_train_angles).all() or not np.isfinite(
        X_validation_angles
    ).all():
        raise ValueError("Frozen preprocessing produced non-finite angles")

    initial_theta = np.random.default_rng(SEED + 1000).normal(
        0.0, 0.05, state["theta"].size
    )
    thetas = {"initial": initial_theta, "trained": state["theta"]}
    simulator, circuit_info = build_measurement_circuits(8)
    if (
        circuit_info["n_qubits"] != 8
        or circuit_info["n_quantum_parameters"] != 48
        or circuit_info["readout_features"] != 45
        or circuit_info["hidden_size"] != READOUT_HIDDEN_SIZE
    ):
        raise RuntimeError("Frozen Q8 circuit/readout dimensions do not match")

    train_quantum_features = {}
    for key, theta in thetas.items():
        train_quantum_features[key] = _simulate_readout(
            simulator,
            circuit_info,
            X_train_angles,
            theta,
            SHOTS,
            TRAIN_FEATURE_SEED,
        )
    if any(
        not np.isfinite(values).all()
        for values in train_quantum_features.values()
    ):
        raise ValueError("Non-finite TRAIN quantum features")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    cv_splits = list(cv.split(X_train_angles, y_train))
    readout_searches, readout_cv = _fit_new_readouts(
        train_quantum_features, y_train, cv_splits
    )
    control_searches, control_cv = _fit_classical_controls(
        X_train_angles, y_train, cv_splits
    )

    validation_quantum_features = {}
    for key, theta in thetas.items():
        validation_quantum_features[key] = _simulate_readout(
            simulator,
            circuit_info,
            X_validation_angles,
            theta,
            SHOTS,
            VALIDATION_FEATURE_SEED,
        )
    display_names = {
        "initial": "A: Initial theta + new readout",
        "trained": "B: Trained theta + new readout",
    }
    validation_predictions = {
        display_names[key]: search.best_estimator_.predict(
            validation_quantum_features[key]
        ).astype(np.int64)
        for key, search in readout_searches.items()
    }
    validation_predictions.update(
        {
            name: search.best_estimator_.predict(X_validation_angles).astype(np.int64)
            for name, search in control_searches.items()
        }
    )

    old_head = tuple(state[name] for name in ("W1", "b1", "W2", "b2"))
    old_head_probabilities = _head_probabilities(
        validation_quantum_features["trained"], old_head
    )
    validation_predictions["Old readout / trained theta"] = (
        old_head_probabilities.argmax(axis=1).astype(np.int64)
    )

    bootstrap_indices = _stratified_bootstrap_indices(
        y_validation, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
    )
    metrics_by_model = {}
    bootstrap_by_model = {}
    for name, predictions in validation_predictions.items():
        metrics_by_model[name] = _prediction_metrics(y_validation, predictions)
        bootstrap_by_model[name] = _bootstrap_metric_values(
            y_validation, predictions, bootstrap_indices
        )
        metrics_by_model[name]["confidence_intervals_95"] = _metric_intervals(
            bootstrap_by_model[name]
        )

    comparisons = []
    model_rows = []
    display_names["old_readout"] = "Old readout / trained theta"
    for key in ("initial", "trained"):
        name = display_names[key]
        metrics = metrics_by_model[name]
        cv_summary = readout_cv[key]
        model_rows.append(
            {
                "record_type": "model",
                "comparison": name,
                "accuracy": metrics["accuracy"],
                "accuracy_ci95_low": metrics["confidence_intervals_95"]["accuracy"][0],
                "accuracy_ci95_high": metrics["confidence_intervals_95"]["accuracy"][1],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "balanced_accuracy_ci95_low": metrics["confidence_intervals_95"][
                    "balanced_accuracy"
                ][0],
                "balanced_accuracy_ci95_high": metrics["confidence_intervals_95"][
                    "balanced_accuracy"
                ][1],
                "macro_f1": metrics["macro_f1"],
                "macro_f1_ci95_low": metrics["confidence_intervals_95"]["macro_f1"][0],
                "macro_f1_ci95_high": metrics["confidence_intervals_95"]["macro_f1"][1],
                "cv_best_balanced_accuracy": cv_summary[
                    "best_cv_balanced_accuracy"
                ],
                "cv_best_params": json.dumps(cv_summary["best_params"], sort_keys=True),
            }
        )
    old_metrics_row = metrics_by_model["Old readout / trained theta"]
    old_ci = old_metrics_row["confidence_intervals_95"]
    model_rows.append(
        {
            "record_type": "model",
            "comparison": "Old readout / trained theta",
            "accuracy": old_metrics_row["accuracy"],
            "accuracy_ci95_low": old_ci["accuracy"][0],
            "accuracy_ci95_high": old_ci["accuracy"][1],
            "balanced_accuracy": old_metrics_row["balanced_accuracy"],
            "balanced_accuracy_ci95_low": old_ci["balanced_accuracy"][0],
            "balanced_accuracy_ci95_high": old_ci["balanced_accuracy"][1],
            "macro_f1": old_metrics_row["macro_f1"],
            "macro_f1_ci95_low": old_ci["macro_f1"][0],
            "macro_f1_ci95_high": old_ci["macro_f1"][1],
            "cv_best_balanced_accuracy": "",
            "cv_best_params": "historical frozen head; no CV/refit",
        }
    )

    pair_specs = [
        ("A_INITIAL_MINUS_B_TRAINED", "A: Initial theta + new readout", "B: Trained theta + new readout"),
        ("A_INITIAL_MINUS_OLD_HEAD", "A: Initial theta + new readout", "Old readout / trained theta"),
        ("B_TRAINED_MINUS_OLD_HEAD", "B: Trained theta + new readout", "Old readout / trained theta"),
        ("A_INITIAL_MINUS_SVM", "A: Initial theta + new readout", "SVM RBF"),
        ("B_TRAINED_MINUS_SVM", "B: Trained theta + new readout", "SVM RBF"),
        ("A_INITIAL_MINUS_RFF", "A: Initial theta + new readout", "RFF + Logistic"),
        ("B_TRAINED_MINUS_RFF", "B: Trained theta + new readout", "RFF + Logistic"),
    ]
    for label, left_name, right_name in pair_specs:
        left_metrics = metrics_by_model[left_name]
        right_metrics = metrics_by_model[right_name]
        left_bootstrap = bootstrap_by_model[left_name]
        right_bootstrap = bootstrap_by_model[right_name]
        paired = left_bootstrap - right_bootstrap
        ci = _metric_intervals(paired)
        comparisons.append(
            {
                "record_type": "paired_difference",
                "comparison": label,
                "accuracy": left_metrics["accuracy"] - right_metrics["accuracy"],
                "accuracy_ci95_low": ci["accuracy"][0],
                "accuracy_ci95_high": ci["accuracy"][1],
                "balanced_accuracy": left_metrics["balanced_accuracy"]
                - right_metrics["balanced_accuracy"],
                "balanced_accuracy_ci95_low": ci["balanced_accuracy"][0],
                "balanced_accuracy_ci95_high": ci["balanced_accuracy"][1],
                "macro_f1": left_metrics["macro_f1"] - right_metrics["macro_f1"],
                "macro_f1_ci95_low": ci["macro_f1"][0],
                "macro_f1_ci95_high": ci["macro_f1"][1],
                "cv_best_balanced_accuracy": "",
                "cv_best_params": "left minus right; paired bootstrap",
            }
        )

    _classical_names = [
        "Logistic Regression",
        "RFF + Logistic",
        "SVM RBF",
        "MLP (64)",
    ]
    classical_rows = []
    for name in _classical_names:
        metrics = metrics_by_model[name]
        cv_summary = control_cv[name]
        classical_rows.append(
            {
                "model": name,
                "best_params": json.dumps(cv_summary["best_params"], sort_keys=True),
                "best_cv_balanced_accuracy": cv_summary[
                    "best_cv_balanced_accuracy"
                ],
                "cv_candidate_scores": json.dumps(
                    cv_summary["candidate_scores"], sort_keys=True
                ),
                "fit_rows": int(len(y_train)),
                "validation_rows": int(len(y_validation)),
                "accuracy": metrics["accuracy"],
                "accuracy_ci95_low": metrics["confidence_intervals_95"]["accuracy"][0],
                "accuracy_ci95_high": metrics["confidence_intervals_95"]["accuracy"][1],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "balanced_accuracy_ci95_low": metrics["confidence_intervals_95"][
                    "balanced_accuracy"
                ][0],
                "balanced_accuracy_ci95_high": metrics["confidence_intervals_95"][
                    "balanced_accuracy"
                ][1],
                "macro_f1": metrics["macro_f1"],
                "macro_f1_ci95_low": metrics["confidence_intervals_95"]["macro_f1"][0],
                "macro_f1_ci95_high": metrics["confidence_intervals_95"]["macro_f1"][1],
                "fit_warnings": " | ".join(cv_summary["fit_warnings"]),
            }
        )

    per_class_rows = []
    for model_name, metrics in metrics_by_model.items():
        class_samples = _bootstrap_per_class_values(
            y_validation,
            validation_predictions[model_name],
            bootstrap_indices,
        )
        for class_id, class_metric in enumerate(metrics["per_class"]):
            intervals = [
                [
                    float(np.quantile(class_samples[:, class_id, metric_index], 0.025)),
                    float(np.quantile(class_samples[:, class_id, metric_index], 0.975)),
                ]
                for metric_index in range(3)
            ]
            per_class_rows.append(
                {
                    "model": model_name,
                    **class_metric,
                    "precision_ci95_low": intervals[0][0],
                    "precision_ci95_high": intervals[0][1],
                    "recall_ci95_low": intervals[1][0],
                    "recall_ci95_high": intervals[1][1],
                    "f1_ci95_low": intervals[2][0],
                    "f1_ci95_high": intervals[2][1],
                }
            )

    if _sha256_file(MODEL_DIR / model_manifest["model_state_file"]) != original_model_hash:
        raise RuntimeError("Frozen Q8 model state changed during the experiment")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    confusion_dir = OUTPUT_DIR / "Q8_CONFUSION_MATRICES"
    figures_dir = OUTPUT_DIR / "figures"
    confusion_dir.mkdir()
    figures_dir.mkdir()

    feature_arrays = {
        "X_train_angles": X_train_angles,
        "X_validation_angles": X_validation_angles,
        "y_train": y_train,
        "y_validation": y_validation,
        "quantum_train_initial_theta": train_quantum_features["initial"],
        "quantum_train_trained_theta": train_quantum_features["trained"],
        "quantum_validation_initial_theta": validation_quantum_features["initial"],
        "quantum_validation_trained_theta": validation_quantum_features["trained"],
    }
    feature_path = OUTPUT_DIR / "Q8_FEATURES.npz"
    with feature_path.open("wb") as stream:
        np.savez_compressed(stream, **feature_arrays)
    feature_array_hashes = {
        name: _array_sha256(values) for name, values in feature_arrays.items()
    }

    readout_path = OUTPUT_DIR / "Q8_READOUT_STATES.npz"
    readout_state_hash = _save_readout_arrays(readout_path, readout_searches)

    model_to_file = {
        "A_initial_theta_new_readout": display_names["initial"],
        "B_trained_theta_new_readout": display_names["trained"],
        "old_readout_trained_theta": "Old readout / trained theta",
        "logistic_regression": "Logistic Regression",
        "rff_logistic": "RFF + Logistic",
        "svm_rbf": "SVM RBF",
        "mlp_64": "MLP (64)",
    }
    for filename, model_name in model_to_file.items():
        matrix = np.asarray(metrics_by_model[model_name]["confusion_matrix"])
        with (confusion_dir / f"{filename}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["true_class"] + [f"pred_{i}" for i in range(N_CLASSES)])
            for class_id, row in enumerate(matrix):
                writer.writerow([class_id] + row.astype(int).tolist())

    _csv(
        OUTPUT_DIR / "Q8_READOUT_COMPARISON.csv",
        list(model_rows[0].keys()),
        model_rows + comparisons,
    )
    _csv(
        OUTPUT_DIR / "Q8_CLASSICAL_CONTROLS.csv",
        list(classical_rows[0].keys()),
        classical_rows,
    )
    _csv(
        OUTPUT_DIR / "Q8_PER_CLASS_METRICS.csv",
        list(per_class_rows[0].keys()),
        per_class_rows,
    )

    feature_manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "frozen_model_state_sha256": original_model_hash,
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_manifest_sha256": _sha256_file(
            DATASET_DIR / "dataset_manifest.json"
        ),
        "source_dataset_file_sha256": dataset_manifest["file_sha256"],
        "split_shapes": {
            "train": list(X_train_angles.shape),
            "validation": list(X_validation_angles.shape),
        },
        "test_accessed": False,
        "quantum_feature_extraction": {
            "backend": "Qiskit Aer matrix_product_state",
            "simulator_only": True,
            "shots_per_circuit": SHOTS,
            "logical_qubits": 8,
            "theta_count": 48,
            "measurement_bases": list(READOUT_BASES),
            "basis_order": "Z, X, Y; 15 features per basis",
            "within_basis_order": [
                "single-qubit expectations q0..q7",
                "adjacent-pair expectations (q0,q1)..(q6,q7)",
            ],
            "train_seed_shared_by_theta_variants": TRAIN_FEATURE_SEED,
            "validation_seed_shared_by_theta_variants": VALIDATION_FEATURE_SEED,
            "circuit_instances": {
                "per_theta": (len(y_train) + len(y_validation)) * len(READOUT_BASES),
                "both_theta_variants": (
                    2 * (len(y_train) + len(y_validation)) * len(READOUT_BASES)
                ),
            },
        },
        "feature_archive": {
            "file": feature_path.name,
            "sha256": _sha256_file(feature_path),
            "array_sha256": feature_array_hashes,
        },
    }
    (OUTPUT_DIR / "Q8_FEATURE_MANIFEST.json").write_text(
        json.dumps(feature_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    readout_manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "QNIM_Q8_READOUT_RECOVERY_V1",
        "frozen_source_model_id": MODEL_ID,
        "frozen_source_model_state_sha256": original_model_hash,
        "frozen_source_model_modified": False,
        "theta_variants": {
            "initial": {
                "source": "same seed and initialization formula as QNIM_Q8_HW_V1",
                "theta_sha256": _array_sha256(initial_theta),
            },
            "trained": {
                "source": "frozen theta from QNIM_Q8_HW_V1",
                "theta_sha256": _array_sha256(state["theta"]),
            },
        },
        "readout_architecture": {
            "type": "sklearn MLPClassifier",
            "input_features": 45,
            "hidden_layers": [READOUT_HIDDEN_SIZE],
            "activation": "relu",
            "output_classes": N_CLASSES,
            "solver": "adam",
            "batch_size": 64,
            "max_iter": 1000,
            "early_stopping": False,
            "random_state": 42,
            "identical_search_space_and_configuration_for_A_and_B": True,
            "parameter_grid": {
                "alpha": [1e-4, 1e-2],
                "learning_rate_init": [1e-3, 1e-2],
            },
        },
        "cross_validation": {
            "dataset": "TRAIN only",
            "folds": CV_FOLDS,
            "stratified": True,
            "shuffle": True,
            "random_state": CV_SEED,
            "same_exact_folds_for_all_models": True,
            "selection_metric": "balanced_accuracy",
            "validation_used_for_selection": False,
            "new_quantum_readouts": readout_cv,
            "classical_controls": control_cv,
        },
        "validation_evaluation": {
            "rows": int(len(y_validation)),
            "examples_per_class": 50,
            "metric_intervals": (
                "95% stratified bootstrap; paired model differences reuse the "
                "same resampled validation rows; 2000 replicates"
            ),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "conditional_on_one_128_shot_feature_extraction": True,
        },
        "classical_control_feature_space": (
            "Same frozen TRAIN-fit PCA8 -> StandardScaler -> pi*tanh(z/2) inputs"
        ),
        "readout_states": {
            "file": readout_path.name,
            "sha256": readout_state_hash,
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
        },
        "test_accessed": False,
        "ibm_runtime_initialized": False,
        "qpu_jobs_submitted": False,
    }
    (OUTPUT_DIR / "Q8_READOUT_MANIFEST.json").write_text(
        json.dumps(readout_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    figure_entries = []
    plot_order = [
        ("A: Initial theta + new readout", "A initial θ"),
        ("B: Trained theta + new readout", "B trained θ"),
        ("Old readout / trained theta", "Old head"),
        ("SVM RBF", "SVM RBF"),
        ("RFF + Logistic", "RFF + LR"),
        ("Logistic Regression", "Logistic"),
        ("MLP (64)", "MLP 64"),
    ]
    for model_name, label in plot_order:
        metrics = metrics_by_model[model_name]
        ci = metrics["confidence_intervals_95"]["balanced_accuracy"]
        figure_entries.append(
            {
                "label": label,
                "value": metrics["balanced_accuracy"],
                "ci_low": ci[0],
                "ci_high": ci[1],
            }
        )
    _write_svg(figures_dir / "q8_readout_recovery_balanced_accuracy.svg", figure_entries)

    paired_ab = _paired_difference(
        y_validation,
        validation_predictions["A: Initial theta + new readout"],
        validation_predictions["B: Trained theta + new readout"],
        bootstrap_indices,
    )
    a_vs_b_ba_low, a_vs_b_ba_high = paired_ab["confidence_intervals_95"][
        "balanced_accuracy"
    ]
    a_b_more_useful = a_vs_b_ba_low > 0
    b_more_useful = a_vs_b_ba_high < 0
    old_delta = _paired_difference(
        y_validation,
        validation_predictions["B: Trained theta + new readout"],
        validation_predictions["Old readout / trained theta"],
        bootstrap_indices,
    )
    old_head_aligned = (
        old_delta["confidence_intervals_95"]["balanced_accuracy"][0] > 0
    )
    b_vs_svm = _paired_difference(
        y_validation,
        validation_predictions["B: Trained theta + new readout"],
        validation_predictions["SVM RBF"],
        bootstrap_indices,
    )
    b_vs_rff = _paired_difference(
        y_validation,
        validation_predictions["B: Trained theta + new readout"],
        validation_predictions["RFF + Logistic"],
        bootstrap_indices,
    )
    qnim_beats_both_classical = (
        b_vs_svm["confidence_intervals_95"]["balanced_accuracy"][0] > 0
        and b_vs_rff["confidence_intervals_95"]["balanced_accuracy"][0] > 0
    )
    a_metrics = metrics_by_model["A: Initial theta + new readout"]
    b_metrics = metrics_by_model["B: Trained theta + new readout"]
    old_metrics = metrics_by_model["Old readout / trained theta"]
    svm_metrics = metrics_by_model["SVM RBF"]
    rff_metrics = metrics_by_model["RFF + Logistic"]
    initial_cv = readout_cv["initial"]["best_cv_balanced_accuracy"]
    trained_cv = readout_cv["trained"]["best_cv_balanced_accuracy"]

    if a_b_more_useful:
        theta_answer = (
            "A (initial theta) is more useful on validation: the paired 95% CI "
            "for A minus B balanced accuracy is entirely above zero."
        )
    elif b_more_useful:
        theta_answer = (
            "B (trained theta) is more useful on validation: the paired 95% CI "
            "for A minus B balanced accuracy is entirely below zero."
        )
    else:
        theta_answer = (
            "The paired 95% CI for A minus B balanced accuracy includes zero; "
            "this experiment does not resolve a performance difference."
        )
    old_head_answer = (
        "The new readout improves on the old readout with trained theta; the "
        "paired balanced-accuracy difference CI is above zero."
        if old_head_aligned
        else
        "The paired balanced-accuracy CI for the new versus old readout includes "
        "zero or is below zero; readout misalignment is not established by this test."
    )
    control_answer = (
        "The trained-theta QNIM readout exceeds both SVM RBF and RFF+Logistic "
        "with paired 95% balanced-accuracy difference intervals above zero."
        if qnim_beats_both_classical
        else
        "The trained-theta QNIM readout does not show a paired 95% balanced-accuracy "
        "advantage over both SVM RBF and RFF+Logistic."
    )
    report_lines = [
        "# Q8 readout recovery experiment",
        "",
        "## Protocol and integrity",
        "",
        f"- Frozen source: `{MODEL_ID}`; state SHA-256 `{original_model_hash}`.",
        "- A: initial theta from the frozen model's original seed/formula + a new readout. B: frozen trained theta + a new readout.",
        f"- Both theta variants use the exact same {len(y_train)} TRAIN examples and the same {CV_FOLDS} stratified CV folds; the readout architecture/grid and selection metric are identical.",
        "- All PCA/scaler parameters and theta values were loaded, not refit or changed. CV selection used TRAIN only. Validation was used only after readout selection.",
        f"- Classical controls use the same frozen PCA8/scaler/angle inputs, {len(y_train)} TRAIN examples, folds, and balanced-accuracy selection criterion.",
        f"- Feature extraction: local Aer MPS, {SHOTS} shots per circuit, three bases Z/X/Y. No IBM Runtime, Sampler, or QPU job.",
        "- TEST was not accessed; the historical model state hash is unchanged.",
        "",
        "## Validation results (650 examples)",
        "",
        "| Model | Balanced accuracy (95% CI) | Accuracy | Macro-F1 | CV best balanced accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in (
        "A: Initial theta + new readout",
        "B: Trained theta + new readout",
        "Old readout / trained theta",
        "Logistic Regression",
        "RFF + Logistic",
        "SVM RBF",
        "MLP (64)",
    ):
        metrics = metrics_by_model[name]
        ba_ci = metrics["confidence_intervals_95"]["balanced_accuracy"]
        cv_score = (
            readout_cv["initial"]["best_cv_balanced_accuracy"]
            if name.startswith("A:")
            else readout_cv["trained"]["best_cv_balanced_accuracy"]
            if name.startswith("B:")
            else control_cv[name]["best_cv_balanced_accuracy"]
            if name in control_cv
            else "not CV fitted (historical frozen head)"
        )
        report_lines.append(
            f"| {name} | {metrics['balanced_accuracy']:.4f} "
            f"({ba_ci[0]:.4f}, {ba_ci[1]:.4f}) | "
            f"{metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} | {cv_score} |"
        )
    report_lines.extend(
        [
            "",
            "Intervals are 95% paired stratified bootstrap over validation examples (2,000 replicates), conditional on the single 128-shot feature extraction; they do not include repeated-run shot noise.",
            "",
            "## Paired comparisons",
            "",
            f"- **A vs B:** A balanced accuracy {a_metrics['balanced_accuracy']:.4f}; B {b_metrics['balanced_accuracy']:.4f}; A−B paired difference {paired_ab['balanced_accuracy']:.4f}, 95% CI {paired_ab['confidence_intervals_95']['balanced_accuracy']}.",
            f"- **New vs old readout on trained theta:** new B {b_metrics['balanced_accuracy']:.4f}; old head {old_metrics['balanced_accuracy']:.4f}; paired difference {old_delta['balanced_accuracy']:.4f}, 95% CI {old_delta['confidence_intervals_95']['balanced_accuracy']}.",
            f"- **B vs SVM RBF:** {b_vs_svm['balanced_accuracy']:.4f}, 95% paired CI {b_vs_svm['confidence_intervals_95']['balanced_accuracy']}; SVM BA {svm_metrics['balanced_accuracy']:.4f}.",
            f"- **B vs RFF+Logistic:** {b_vs_rff['balanced_accuracy']:.4f}, 95% paired CI {b_vs_rff['confidence_intervals_95']['balanced_accuracy']}; RFF BA {rff_metrics['balanced_accuracy']:.4f}.",
            "",
            "## Answers",
            "",
            f"1. **Does initial theta produce more useful features?** {theta_answer} CV best scores: A={initial_cv:.4f}, B={trained_cv:.4f}; validation and paired CIs are the primary comparison.",
            f"2. **Was the old readout misaligned?** {old_head_answer}",
            f"3. **Does theta training worsen the representation?** The CV-selected same-architecture readouts provide the direct test; A CV={initial_cv:.4f}, B CV={trained_cv:.4f}, validation A−B CI={paired_ab['confidence_intervals_95']['balanced_accuracy']}. This measures downstream usefulness, not a pure feature-only causal effect.",
            f"4. **Can QNIM beat classical controls?** {control_answer}",
            "",
            "No quantum advantage is claimed. If QNIM remains near chance or below the classical controls, this is a simulator readout-recovery result only and does not justify spending QPU quota.",
            "",
            "See `Q8_READOUT_COMPARISON.csv`, `Q8_CLASSICAL_CONTROLS.csv`, `Q8_PER_CLASS_METRICS.csv`, `Q8_CONFUSION_MATRICES/`, and `figures/` for full metrics.",
        ]
    )
    (OUTPUT_DIR / "READOUT_RECOVERY_REPORT.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    return OUTPUT_DIR


if __name__ == "__main__":
    print(f"Q8 readout recovery outputs written to {run_experiment()}")
