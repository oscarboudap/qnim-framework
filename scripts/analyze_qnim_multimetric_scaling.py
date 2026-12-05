"""Analyze archived physical QNIM scaling results without submitting jobs."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_MATPLOTLIB_CONFIG = tempfile.TemporaryDirectory(
    prefix="qnim-multimetric-mpl-", dir=ROOT
)
os.environ["MPLCONFIGDIR"] = _MATPLOTLIB_CONFIG.name
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import spearmanr

PHYSICAL_ROOT = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
)
INTEGER_DIR = PHYSICAL_ROOT / "q8_to_q16_integer_sweep"
EXTENSION_DIR = PHYSICAL_ROOT / "q18_to_q32_extension"
OUTPUT_DIR = PHYSICAL_ROOT / "q8_to_q32_multimetric_analysis"

MODEL_SIZES = (8, 10, 12, 14, 16, 18, 20, 24, 32)
MEASURED_SIZES = (8, 10, 12, 14, 16, 18, 20)
N_CLASSES = 13
SHOTS_PER_PUB = 128
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20261129
PERMUTATION_REPLICATES = 9_999
PERMUTATION_SEED = 20261130
SHOT_BOOTSTRAP_REPLICATES = 250
SHOT_BOOTSTRAP_SEED = 20261131
ECE_BINS = 10
CHANCE = 1.0 / N_CLASSES

METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "matthews_correlation_coefficient",
    "cohen_kappa",
    "roc_auc_ovr_macro",
    "pr_auc_macro",
    "log_loss",
    "brier_score",
    "ece_top_label",
    "ece_classwise_macro",
)
CLASS_METRICS = ("precision", "recall", "specificity", "f1")
PLOT_METRICS = (
    "balanced_accuracy",
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "matthews_correlation_coefficient",
    "roc_auc_ovr_macro",
)
METRIC_LABELS = {
    "balanced_accuracy": "Balanced accuracy",
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "matthews_correlation_coefficient": "Matthews correlation coefficient",
    "roc_auc_ovr_macro": "Macro ROC-AUC (OvR)",
}
RAW_COUNTS = {
    "Q8_50": PHYSICAL_ROOT
    / "q8_q12_q16"
    / "executions"
    / "20261127T211805Z"
    / "raw_counts"
    / "Q8_50_RAW_COUNTS.jsonl",
    "Q10_50": INTEGER_DIR
    / "executions"
    / "20261127T231818293339Z"
    / "raw_counts"
    / "Q10_50_RAW_COUNTS.jsonl",
    "Q12_50": PHYSICAL_ROOT
    / "q8_q12_q16"
    / "executions"
    / "20261127T211805Z"
    / "raw_counts"
    / "Q12_50_RAW_COUNTS.jsonl",
    "Q14_50": INTEGER_DIR
    / "executions"
    / "20261127T231818293339Z"
    / "raw_counts"
    / "Q14_50_RAW_COUNTS.jsonl",
    "Q16_50": INTEGER_DIR
    / "executions"
    / "20261127T231818293339Z"
    / "raw_counts"
    / "Q16_50_RAW_COUNTS.jsonl",
    "Q18_50": EXTENSION_DIR
    / "executions"
    / "20261128T101100175142Z"
    / "raw_counts"
    / "Q18_50_RAW_COUNTS.jsonl",
    "Q20_50": EXTENSION_DIR
    / "executions"
    / "20261128T101100175142Z"
    / "raw_counts"
    / "Q20_50_RAW_COUNTS.jsonl",
}
CALIBRATION_SNAPSHOTS = {
    "Q8_50": PHYSICAL_ROOT
    / "q8_q12_q16"
    / "executions"
    / "20261127T211805Z"
    / "calibration"
    / "Q8_50_CALIBRATION.json",
    "Q10_50": INTEGER_DIR
    / "executions"
    / "20261127T231818293339Z"
    / "calibration"
    / "Q10_50_CALIBRATION.json",
    "Q12_50": PHYSICAL_ROOT
    / "q8_q12_q16"
    / "executions"
    / "20261127T211805Z"
    / "calibration"
    / "Q12_50_CALIBRATION.json",
    "Q14_50": INTEGER_DIR
    / "executions"
    / "20261127T231818293339Z"
    / "calibration"
    / "Q14_50_CALIBRATION.json",
    "Q16_50": INTEGER_DIR
    / "executions"
    / "20261127T231818293339Z"
    / "calibration"
    / "Q16_50_CALIBRATION.json",
    "Q18_50": EXTENSION_DIR
    / "executions"
    / "20261128T101100175142Z"
    / "calibration"
    / "Q18_50_CALIBRATION.json",
    "Q20_50": EXTENSION_DIR
    / "executions"
    / "20261128T101100175142Z"
    / "calibration"
    / "Q20_50_CALIBRATION.json",
}
RESOURCE_FILES = (
    INTEGER_DIR / "QNIM_SCALING_RESOURCE_USAGE.json",
    EXTENSION_DIR / "QNIM_SCALING_RESOURCE_USAGE.json",
)

from scripts.run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    READOUT_BASES,
    _head_probabilities,
    counts_to_readout,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_text(path: Path, value: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def _json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _finite_or_none(value: float | np.floating[Any]) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


def _ece(confidence: np.ndarray, outcome: np.ndarray) -> float:
    bin_ids = np.minimum((confidence * ECE_BINS).astype(np.int64), ECE_BINS - 1)
    total = confidence.size
    value = 0.0
    for bin_id in range(ECE_BINS):
        selected = bin_ids == bin_id
        if selected.any():
            value += (
                selected.sum()
                / total
                * abs(float(outcome[selected].mean() - confidence[selected].mean()))
            )
    return float(value)


def _classification_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    predictions = probabilities.argmax(axis=1)
    matrix = np.bincount(
        labels * N_CLASSES + predictions, minlength=N_CLASSES * N_CLASSES
    ).reshape(N_CLASSES, N_CLASSES)
    true_positive = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted_support = matrix.sum(axis=0).astype(np.float64)
    false_positive = predicted_support - true_positive
    false_negative = support - true_positive
    total = float(matrix.sum())
    true_negative = total - true_positive - false_positive - false_negative
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, support)
    specificity = _safe_divide(true_negative, true_negative + false_positive)
    f1 = _safe_divide(
        2.0 * true_positive,
        2.0 * true_positive + false_positive + false_negative,
    )
    macro_precision = float(precision.mean())
    macro_recall = float(recall.mean())
    macro_f1 = float(f1.mean())
    accuracy = float(true_positive.sum() / total)
    expected_agreement = float(np.dot(support, predicted_support) / total**2)
    cohen_kappa = (
        (accuracy - expected_agreement) / (1.0 - expected_agreement)
        if expected_agreement < 1.0
        else 0.0
    )
    numerator = total * true_positive.sum() - np.dot(support, predicted_support)
    denominator = math.sqrt(
        max(
            0.0,
            (total**2 - np.dot(predicted_support, predicted_support))
            * (total**2 - np.dot(support, support)),
        )
    )
    mcc = float(numerator / denominator) if denominator else 0.0

    one_hot = np.eye(N_CLASSES, dtype=np.float64)[labels]
    top_probabilities = probabilities.max(axis=1)
    top_correct = (predictions == labels).astype(np.float64)
    classwise_ece = np.mean(
        [
            _ece(probabilities[:, class_id], one_hot[:, class_id])
            for class_id in range(N_CLASSES)
        ]
    )
    clipped = np.clip(probabilities, 1e-15, 1.0)
    log_loss = float(-np.log(clipped[np.arange(labels.size), labels]).mean())
    brier = float(((probabilities - one_hot) ** 2).sum(axis=1).mean())
    metrics = {
        "accuracy": accuracy,
        "balanced_accuracy": macro_recall,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": float(np.average(precision, weights=support)),
        "weighted_recall": float(np.average(recall, weights=support)),
        "weighted_f1": float(np.average(f1, weights=support)),
        "matthews_correlation_coefficient": mcc,
        "cohen_kappa": float(cohen_kappa),
        "roc_auc_ovr_macro": float(
            roc_auc_score(
                labels,
                probabilities,
                labels=np.arange(N_CLASSES),
                multi_class="ovr",
                average="macro",
            )
        ),
        "pr_auc_macro": float(
            average_precision_score(one_hot, probabilities, average="macro")
        ),
        "log_loss": log_loss,
        "brier_score": brier,
        "ece_top_label": _ece(top_probabilities, top_correct),
        "ece_classwise_macro": float(classwise_ece),
    }
    per_class = {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "support": support,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }
    return metrics, per_class


def _stratified_bootstrap_indices(
    labels: np.ndarray, replicates: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = [
        rng.choice(
            np.flatnonzero(labels == class_id),
            size=(replicates, int(np.sum(labels == class_id))),
            replace=True,
        )
        for class_id in range(N_CLASSES)
    ]
    return np.concatenate(draws, axis=1)


def _holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running_max = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        running_max = max(running_max, (count - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted.tolist()


def _paired_balanced_accuracy_permutation(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    replicates: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    correct_delta = (predictions_b == labels).astype(np.int8) - (
        predictions_a == labels
    ).astype(np.int8)
    observed = float(
        np.mean(
            [
                correct_delta[labels == class_id].mean()
                for class_id in range(N_CLASSES)
            ]
        )
    )
    signs = rng.integers(0, 2, size=(replicates, labels.size), dtype=np.int8) * 2 - 1
    permuted = np.zeros(replicates, dtype=np.float64)
    for class_id in range(N_CLASSES):
        selected = labels == class_id
        permuted += (
            signs[:, selected] * correct_delta[selected]
        ).mean(axis=1) / N_CLASSES
    return float((np.count_nonzero(np.abs(permuted) >= abs(observed)) + 1) / (replicates + 1))


def _feature_distribution(
    counts: dict[str, int], n_qubits: int
) -> tuple[np.ndarray, np.ndarray]:
    total = sum(counts.values())
    if total != SHOTS_PER_PUB:
        raise ValueError(f"Expected {SHOTS_PER_PUB} shots, found {total}")
    bitstrings = list(counts)
    outcomes = np.empty((len(bitstrings), n_qubits), dtype=np.float64)
    for row, bitstring in enumerate(bitstrings):
        bits = "".join(bitstring.split())[-n_qubits:].rjust(n_qubits, "0")
        if len(bits) != n_qubits or any(bit not in "01" for bit in bits):
            raise ValueError(f"Invalid {n_qubits}-qubit bitstring in raw counts")
        outcomes[row] = [
            1.0 - 2.0 * int(bits[-(qubit + 1)]) for qubit in range(n_qubits)
        ]
    features = np.concatenate((outcomes, outcomes[:, :-1] * outcomes[:, 1:]), axis=1)
    probabilities = np.asarray([counts[key] / total for key in bitstrings])
    return features, probabilities


def _observables_for_model(
    model_id: str,
    n_qubits: int,
    raw_path: Path,
    expected_hash: str,
    expected_job_id: str,
    labels_by_row: dict[int, int],
    example_ids_by_row: dict[int, str],
) -> tuple[
    dict[tuple[int, str], dict[str, int]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, np.ndarray]],
    dict[int, list[tuple[np.ndarray, np.ndarray]]],
]:
    if _sha256(raw_path) != expected_hash:
        raise ValueError(f"{model_id} raw-count SHA-256 mismatch")
    counts_by_row_basis: dict[tuple[int, str], dict[str, int]] = {}
    with raw_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            row = int(record["validation_row"])
            basis = str(record["basis"])
            if (
                record["model_id"] != model_id
                or record["job_id"] != expected_job_id
                or record["example_id"] != example_ids_by_row[row]
                or int(record["true_label"]) != labels_by_row[row]
                or int(record["class_id"]) != labels_by_row[row]
                or basis not in READOUT_BASES
                or int(record["shots_requested"]) != SHOTS_PER_PUB
                or int(record["shots_observed"]) != SHOTS_PER_PUB
            ):
                raise ValueError(f"{model_id} raw-count metadata mismatch at row {row}")
            key = (row, basis)
            if key in counts_by_row_basis:
                raise ValueError(f"Duplicate raw PUB for {model_id}: {key}")
            counts = {str(k): int(v) for k, v in record["counts"].items()}
            if any(value <= 0 for value in counts.values()) or sum(counts.values()) != SHOTS_PER_PUB:
                raise ValueError(f"Invalid shot counts for {model_id}: {key}")
            counts_by_row_basis[key] = counts
    expected_keys = {
        (row, basis) for row in labels_by_row for basis in READOUT_BASES
    }
    if set(counts_by_row_basis) != expected_keys:
        raise ValueError(f"{model_id} raw PUB set is incomplete")

    sample_single: dict[str, np.ndarray] = {}
    sample_pair: dict[str, np.ndarray] = {}
    feature_distributions: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for basis in READOUT_BASES:
        sample_single[basis] = np.empty((len(labels_by_row), n_qubits))
        sample_pair[basis] = np.empty((len(labels_by_row), n_qubits - 1))
    for sample_index, row in enumerate(sorted(labels_by_row)):
        feature_distributions[sample_index] = []
        for basis in READOUT_BASES:
            features, probabilities = _feature_distribution(
                counts_by_row_basis[(row, basis)], n_qubits
            )
            sample_single[basis][sample_index] = (
                probabilities @ features[:, :n_qubits]
            )
            sample_pair[basis][sample_index] = (
                probabilities @ features[:, n_qubits:]
            )
            feature_distributions[sample_index].append((features, probabilities))

    observable_rows: list[dict[str, Any]] = []
    qubit_correlation_rows: list[dict[str, Any]] = []
    for basis in READOUT_BASES:
        for observable_type, values in (
            ("single_pauli_expectation", sample_single[basis]),
            ("nearest_neighbor_same_pauli_correlation", sample_pair[basis]),
        ):
            flattened = values.ravel()
            shot_se = np.sqrt(np.maximum(0.0, 1.0 - flattened**2) / SHOTS_PER_PUB)
            observable_rows.append(
                {
                    "model_id": model_id,
                    "qubits": n_qubits,
                    "basis": basis,
                    "observable_type": observable_type,
                    "number_of_expectations": int(flattened.size),
                    "mean": float(flattened.mean()),
                    "standard_deviation": float(flattened.std(ddof=1)),
                    "mean_absolute_value": float(np.abs(flattened).mean()),
                    "p05": float(np.quantile(flattened, 0.05)),
                    "median": float(np.quantile(flattened, 0.50)),
                    "p95": float(np.quantile(flattened, 0.95)),
                    "minimum": float(flattened.min()),
                    "maximum": float(flattened.max()),
                    "mean_single_pub_shot_standard_error": float(shot_se.mean()),
                    "p95_single_pub_shot_standard_error": float(
                        np.quantile(shot_se, 0.95)
                    ),
                }
            )
        matrix = np.corrcoef(sample_single[basis], rowvar=False)
        upper = np.triu_indices(n_qubits, k=1)
        for qubit_a, qubit_b in zip(*upper):
            value = float(matrix[qubit_a, qubit_b])
            qubit_correlation_rows.append(
                {
                    "model_id": model_id,
                    "qubits": n_qubits,
                    "basis": basis,
                    "qubit_a": int(qubit_a),
                    "qubit_b": int(qubit_b),
                    "pearson_correlation_across_validation_examples": _finite_or_none(
                        value
                    ),
                }
            )
        adjacent = np.asarray(
            [
                matrix[index, index + 1]
                for index in range(n_qubits - 1)
            ],
            dtype=np.float64,
        )
        observable_rows.append(
            {
                "model_id": model_id,
                "qubits": n_qubits,
                "basis": basis,
                "observable_type": "across_example_qubit_expectation_correlation",
                "number_of_expectations": int(np.isfinite(matrix[upper]).sum()),
                "mean": _finite_or_none(float(np.nanmean(matrix[upper]))),
                "standard_deviation": _finite_or_none(
                    float(np.nanstd(matrix[upper], ddof=1))
                ),
                "mean_absolute_value": _finite_or_none(
                    float(np.nanmean(np.abs(matrix[upper])))
                ),
                "p05": _finite_or_none(float(np.nanquantile(matrix[upper], 0.05))),
                "median": _finite_or_none(float(np.nanquantile(matrix[upper], 0.50))),
                "p95": _finite_or_none(float(np.nanquantile(matrix[upper], 0.95))),
                "minimum": _finite_or_none(float(np.nanmin(matrix[upper]))),
                "maximum": _finite_or_none(float(np.nanmax(matrix[upper]))),
                "mean_single_pub_shot_standard_error": None,
                "p95_single_pub_shot_standard_error": None,
                "mean_adjacent_qubit_expectation_correlation": _finite_or_none(
                    float(np.nanmean(adjacent))
                ),
            }
        )
    return (
        counts_by_row_basis,
        observable_rows,
        qubit_correlation_rows,
        {"single": sample_single, "pair": sample_pair},
        feature_distributions,
    )


def _shot_prediction_stability(
    model_id: str,
    n_qubits: int,
    labels: np.ndarray,
    nominal_predictions: np.ndarray,
    example_ids: list[str],
    feature_distributions: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    state: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(SHOT_BOOTSTRAP_SEED + n_qubits)
    prediction_counts = np.zeros((labels.size, N_CLASSES), dtype=np.int32)
    weights = tuple(state[key] for key in ("W1", "b1", "W2", "b2"))
    feature_width = 2 * n_qubits - 1
    sampled_features = np.empty(
        (SHOT_BOOTSTRAP_REPLICATES, labels.size, 3 * feature_width)
    )
    for row in range(labels.size):
        for basis_index, (feature_matrix, probabilities) in enumerate(
            feature_distributions[row]
        ):
            sampled_counts = rng.multinomial(
                SHOTS_PER_PUB, probabilities, size=SHOT_BOOTSTRAP_REPLICATES
            )
            start = basis_index * feature_width
            sampled_features[:, row, start : start + feature_width] = (
                sampled_counts @ feature_matrix
            ) / SHOTS_PER_PUB
    for replicate in range(SHOT_BOOTSTRAP_REPLICATES):
        sampled_predictions = _head_probabilities(
            sampled_features[replicate], weights
        ).argmax(axis=1)
        np.add.at(
            prediction_counts,
            (np.arange(labels.size), sampled_predictions),
            1,
        )
    stability = prediction_counts[
        np.arange(labels.size), nominal_predictions
    ] / SHOT_BOOTSTRAP_REPLICATES
    modal_predictions = prediction_counts.argmax(axis=1)
    example_rows = [
        {
            "model_id": model_id,
            "qubits": n_qubits,
            "example_id": example_ids[row],
            "true_class": int(labels[row]),
            "nominal_physical_prediction": int(nominal_predictions[row]),
            "modal_shot_resample_prediction": int(modal_predictions[row]),
            "nominal_prediction_stability": float(stability[row]),
        }
        for row in range(labels.size)
    ]
    summary_rows = []
    for class_id in range(N_CLASSES):
        selected = labels == class_id
        values = stability[selected]
        summary_rows.append(
            {
                "model_id": model_id,
                "qubits": n_qubits,
                "class_id": class_id,
                "examples": int(selected.sum()),
                "mean_nominal_prediction_stability": float(values.mean()),
                "median_nominal_prediction_stability": float(np.median(values)),
                "p05_nominal_prediction_stability": float(np.quantile(values, 0.05)),
                "p95_nominal_prediction_stability": float(np.quantile(values, 0.95)),
            }
        )
    summary_rows.append(
        {
            "model_id": model_id,
            "qubits": n_qubits,
            "class_id": "ALL",
            "examples": int(labels.size),
            "mean_nominal_prediction_stability": float(stability.mean()),
            "median_nominal_prediction_stability": float(np.median(stability)),
            "p05_nominal_prediction_stability": float(np.quantile(stability, 0.05)),
            "p95_nominal_prediction_stability": float(np.quantile(stability, 0.95)),
        }
    )
    return example_rows, summary_rows


def _calibration_data(
    model_id: str, stats_model: dict[str, Any], snapshot_path: Path
) -> dict[str, Any]:
    if not snapshot_path.is_file():
        raise FileNotFoundError(snapshot_path)
    snapshot = _json(snapshot_path)
    layout = list(
        stats_model["compiled_circuit_complexity"].get(
            "layout", stats_model["hardware_metrics"].get("layout", [])
        )
    )
    qubit_calibrations = {
        int(item["qubit"]): {
            parameter["name"]: float(parameter["value"])
            for parameter in item.get("parameters", [])
        }
        for item in snapshot.get("qubit_calibrations", [])
    }
    selected_qubits = [qubit_calibrations[q] for q in layout if q in qubit_calibrations]
    readout_errors = [
        item["readout_error"] for item in selected_qubits if "readout_error" in item
    ]
    t1 = [item["T1"] for item in selected_qubits if "T1" in item]
    t2 = [item["T2"] for item in selected_qubits if "T2" in item]
    cz_by_edge: dict[frozenset[int], list[float]] = {}
    for gate in snapshot.get("gate_calibrations", []):
        if gate.get("gate") != "cz" or len(gate.get("qubits", [])) != 2:
            continue
        params = {
            parameter["name"]: float(parameter["value"])
            for parameter in gate.get("parameters", [])
        }
        if "gate_error" in params:
            edge = frozenset(int(q) for q in gate["qubits"])
            cz_by_edge.setdefault(edge, []).append(params["gate_error"])
    route_errors = []
    for left, right in zip(layout, layout[1:]):
        values = cz_by_edge.get(frozenset((left, right)), [])
        if values:
            route_errors.append(float(np.mean(values)))
    hardware_metrics = stats_model.get("hardware_metrics", {})
    calibration = hardware_metrics.get("calibration", {})
    return {
        "model_id": model_id,
        "calibration_snapshot": snapshot_path.relative_to(ROOT).as_posix(),
        "calibration_snapshot_sha256": _sha256(snapshot_path),
        "calibration_captured_at_utc": snapshot.get("captured_at_utc"),
        "layout": layout,
        "physical_qubits_calibrated": len(selected_qubits),
        "mean_readout_error": _finite_or_none(
            float(np.mean(readout_errors)) if readout_errors else math.nan
        ),
        "max_readout_error": _finite_or_none(
            float(np.max(readout_errors)) if readout_errors else math.nan
        ),
        "mean_T1_us": _finite_or_none(
            float(np.mean(t1)) if t1 else math.nan
        ),
        "mean_T2_us": _finite_or_none(
            float(np.mean(t2)) if t2 else math.nan
        ),
        "mean_CZ_error_on_consecutive_layout_edges": _finite_or_none(
            float(np.mean(route_errors)) if route_errors else math.nan
        ),
        "calibration_reported_mean_two_qubit_gate_error": calibration.get(
            "mean_two_qubit_gate_error_on_layout"
        ),
        "calibration_reported_CZ_error_sum_over_prefixes": calibration.get(
            "cz_error_sum_over_prefixes"
        ),
        "calibration_reported_readout_error_sum_over_prefixes": calibration.get(
            "readout_error_sum_over_prefixes"
        ),
        "CZ_edges_calibrated": len(route_errors),
    }


def _resource_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    integer_usage = _json(RESOURCE_FILES[0])
    extension_usage = _json(RESOURCE_FILES[1])
    rows_by_model: dict[str, dict[str, Any]] = {}
    for model_id in ("Q8_50", "Q12_50"):
        detail = integer_usage["historical_q8_q12_additional_hardware_usage"][model_id]
        rows_by_model[model_id] = {
            "job_id": detail["job_id"],
            "runtime_seconds": float(detail["metrics_seconds"]),
            "runtime_usage_seconds": None,
            "account_RU_delta": float(detail["account_ru_delta"]),
        }
    for model_id, detail in integer_usage["per_job"].items():
        rows_by_model[model_id] = {
            "job_id": detail["job_id"],
            "runtime_seconds": float(detail["metrics_quantum_seconds"]),
            "runtime_usage_seconds": float(detail["job_usage_seconds"]),
            "account_RU_delta": float(detail["account_ru_delta"]),
        }
    for detail in extension_usage["jobs"]:
        rows_by_model[detail["model_id"]] = {
            "job_id": detail["job_id"],
            "runtime_seconds": float(detail["reported_actual_seconds_for_budget"]),
            "runtime_usage_seconds": float(detail["job_usage_seconds"]),
            "account_RU_delta": float(detail["account_ru_delta"]),
        }
    for size in MODEL_SIZES:
        model_id = f"Q{size}_50"
        if model_id not in rows_by_model:
            rows_by_model[model_id] = {
                "job_id": "",
                "runtime_seconds": None,
                "runtime_usage_seconds": None,
                "account_RU_delta": None,
            }
    for model_id, detail in rows_by_model.items():
        detail.update(
            {
                "model_id": model_id,
                "qubits": int(model_id[1:].split("_")[0]),
                "pubs": 780 if detail["job_id"] else None,
                "shots": 99_840 if detail["job_id"] else None,
                "source": (
                    "IBM Marrakesh"
                    if detail["job_id"]
                    else "not measured on hardware"
                ),
            }
        )
    measured = [rows_by_model[f"Q{size}_50"] for size in MEASURED_SIZES]
    totals = {
        "jobs_completed": len(measured),
        "pubs": int(sum(row["pubs"] or 0 for row in measured)),
        "shots": int(sum(row["shots"] or 0 for row in measured)),
        "runtime_seconds": float(sum(row["runtime_seconds"] or 0 for row in measured)),
        "account_RU_delta": float(
            sum(row["account_RU_delta"] or 0 for row in measured)
        ),
    }
    return [rows_by_model[f"Q{size}_50"] for size in MODEL_SIZES], totals


def _reliability_rows(
    model_id: str, qubits: int, labels: np.ndarray, probabilities: np.ndarray
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    prediction = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = (prediction == labels).astype(np.float64)
    for bin_id in range(ECE_BINS):
        selected = np.minimum(
            (confidence * ECE_BINS).astype(np.int64), ECE_BINS - 1
        ) == bin_id
        rows.append(
            {
                "model_id": model_id,
                "qubits": qubits,
                "curve_type": "top_label",
                "class_id": "",
                "bin_id": bin_id,
                "sample_count": int(selected.sum()),
                "mean_predicted_probability": (
                    float(confidence[selected].mean()) if selected.any() else None
                ),
                "observed_positive_fraction": (
                    float(correct[selected].mean()) if selected.any() else None
                ),
            }
        )
    for class_id in range(N_CLASSES):
        class_prob = probabilities[:, class_id]
        class_truth = (labels == class_id).astype(np.float64)
        bin_ids = np.minimum(
            (class_prob * ECE_BINS).astype(np.int64), ECE_BINS - 1
        )
        for bin_id in range(ECE_BINS):
            selected = bin_ids == bin_id
            rows.append(
                {
                    "model_id": model_id,
                    "qubits": qubits,
                    "curve_type": "one_vs_rest_class",
                    "class_id": class_id,
                    "bin_id": bin_id,
                    "sample_count": int(selected.sum()),
                    "mean_predicted_probability": (
                        float(class_prob[selected].mean()) if selected.any() else None
                    ),
                    "observed_positive_fraction": (
                        float(class_truth[selected].mean()) if selected.any() else None
                    ),
                }
            )
    return rows


def _plot_metric(
    metric: str,
    summary: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    xs = np.asarray(MEASURED_SIZES, dtype=np.float64)
    ys = np.asarray([summary[f"Q{q}_50"][metric] for q in MEASURED_SIZES])
    lows = np.asarray(
        [summary[f"Q{q}_50"][f"{metric}_ci95_low"] for q in MEASURED_SIZES]
    )
    highs = np.asarray(
        [summary[f"Q{q}_50"][f"{metric}_ci95_high"] for q in MEASURED_SIZES]
    )
    axis.errorbar(
        xs,
        ys,
        yerr=np.vstack((ys - lows, highs - ys)),
        marker="o",
        capsize=3,
        linewidth=1.5,
    )
    axis.set_xticks(MODEL_SIZES, [f"Q{q}" for q in MODEL_SIZES])
    axis.set_xlabel("Logical register size")
    axis.set_ylabel(METRIC_LABELS[metric])
    axis.set_title(f"{METRIC_LABELS[metric]} — IBM Marrakesh only")
    axis.grid(alpha=0.25)
    axis.text(
        0.99,
        0.02,
        "Q24/Q32: not physically measured",
        ha="right",
        va="bottom",
        transform=axis.transAxes,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _write_plots(
    summary: dict[str, dict[str, Any]],
    class_rows: list[dict[str, Any]],
    reliability_rows: list[dict[str, Any]],
    observables_by_model: dict[str, dict[str, dict[str, np.ndarray]]],
) -> list[str]:
    generated = []
    for metric in PLOT_METRICS:
        filename = f"QNIM_MULTIMETRIC_{metric.upper()}.png"
        _plot_metric(metric, summary, OUTPUT_DIR / filename)
        generated.append(filename)

    measured_names = [f"Q{size}_50" for size in MEASURED_SIZES]
    recall_by_class = np.full((N_CLASSES, len(measured_names)), np.nan)
    for row in class_rows:
        if row["metric"] == "recall":
            recall_by_class[int(row["class_id"]), measured_names.index(row["model_id"])] = row[
                "value"
            ]
    fig, axis = plt.subplots(figsize=(10, 5.2))
    image = axis.imshow(recall_by_class, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
    axis.set_xticks(range(len(measured_names)), [f"Q{q}" for q in MEASURED_SIZES])
    axis.set_yticks(range(N_CLASSES), [f"class_{i:02d}" for i in range(N_CLASSES)])
    axis.set_xlabel("Measured physical architecture")
    axis.set_title("Per-class recall — IBM Marrakesh")
    fig.colorbar(image, ax=axis, label="Recall")
    fig.tight_layout()
    filename = "QNIM_MULTIMETRIC_CLASS_RECALL_HEATMAP.png"
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)
    generated.append(filename)

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    for model_id in measured_names:
        selected = [
            row
            for row in reliability_rows
            if row["model_id"] == model_id and row["curve_type"] == "top_label"
        ]
        selected = [
            row for row in selected if row["mean_predicted_probability"] is not None
        ]
        axis.plot(
            [row["mean_predicted_probability"] for row in selected],
            [row["observed_positive_fraction"] for row in selected],
            marker="o",
            label=f"Q{int(model_id[1:].split('_')[0])}",
        )
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Observed accuracy")
    axis.set_title("Top-label reliability — physical softmax probabilities")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    filename = "QNIM_MULTIMETRIC_CALIBRATION_CURVES.png"
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)
    generated.append(filename)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for col, basis in enumerate(READOUT_BASES):
        single_data = [
            observables_by_model[model_id]["single"][basis].ravel()
            for model_id in measured_names
        ]
        pair_data = [
            observables_by_model[model_id]["pair"][basis].ravel()
            for model_id in measured_names
        ]
        axes[0, col].boxplot(single_data, showfliers=False)
        axes[0, col].set_title(f"{basis}: single-qubit expectations")
        axes[1, col].boxplot(pair_data, showfliers=False)
        axes[1, col].set_title(f"{basis}: nearest-neighbor correlations")
        for row in (0, 1):
            axes[row, col].set_xticks(
                range(1, len(measured_names) + 1),
                [f"Q{q}" for q in MEASURED_SIZES],
                rotation=45,
            )
            axes[row, col].set_ylim(-1.05, 1.05)
            axes[row, col].grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Expectation value")
    axes[1, 0].set_ylabel("Expectation value")
    fig.suptitle("Observed expectation-value distributions from raw PUB counts")
    fig.tight_layout()
    filename = "QNIM_MULTIMETRIC_EXPECTATION_DISTRIBUTIONS.png"
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)
    generated.append(filename)
    return generated


def _format_metric(value: Any, percent: bool = False) -> str:
    if value is None:
        return "—"
    number = float(value)
    return f"{100 * number:.2f}%" if percent else f"{number:.4f}"


def _build_report(
    summary: dict[str, dict[str, Any]],
    class_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
    trend_rows: list[dict[str, Any]],
    stability_rows: list[dict[str, Any]],
    physical_rows: list[dict[str, Any]],
    resource_totals: dict[str, Any],
    quality_correlations: list[dict[str, Any]],
    source_hashes: dict[str, str],
    generated_files: list[str],
) -> str:
    measured_ids = [f"Q{size}_50" for size in MEASURED_SIZES]
    class_recall_std = {}
    class_recall_min = {}
    for model_id in measured_ids:
        recalls = [
            row["value"]
            for row in class_rows
            if row["model_id"] == model_id and row["metric"] == "recall"
        ]
        class_recall_std[model_id] = float(np.std(recalls, ddof=0))
        class_recall_min[model_id] = float(np.min(recalls))
    most_even = min(measured_ids, key=lambda model: class_recall_std[model])
    best_for = {
        metric: max(measured_ids, key=lambda model: summary[model][metric])
        for metric in (
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "matthews_correlation_coefficient",
        )
    }
    q8_recall = {
        int(row["class_id"]): row["value"]
        for row in class_rows
        if row["model_id"] == "Q8_50" and row["metric"] == "recall"
    }
    q20_recall = {
        int(row["class_id"]): row["value"]
        for row in class_rows
        if row["model_id"] == "Q20_50" and row["metric"] == "recall"
    }
    improved = [c for c in range(N_CLASSES) if q20_recall[c] > q8_recall[c]]
    worsened = [c for c in range(N_CLASSES) if q20_recall[c] < q8_recall[c]]
    flat = [c for c in range(N_CLASSES) if q20_recall[c] == q8_recall[c]]
    best_text = ", ".join(
        f"{metric.replace('_', ' ')}: Q{best_for[metric][1:].split('_')[0]}"
        for metric in best_for
    )
    measured_table = [
        "| Qubits | Estado físico | Job IBM | Accuracy | Balanced accuracy | Macro-F1 | Macro precision | Macro recall | MCC | Macro ROC-AUC |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for size in MODEL_SIZES:
        model_id = f"Q{size}_50"
        row = summary[model_id]
        if size in MEASURED_SIZES:
            measured_table.append(
                f"| {size} | IBM Marrakesh | {row['physical_job_id']} "
                f"| {_format_metric(row['accuracy'], True)} "
                f"| {_format_metric(row['balanced_accuracy'], True)} "
                f"| {_format_metric(row['macro_f1'], True)} "
                f"| {_format_metric(row['macro_precision'], True)} "
                f"| {_format_metric(row['macro_recall'], True)} "
                f"| {_format_metric(row['matthews_correlation_coefficient'])} "
                f"| {_format_metric(row['roc_auc_ovr_macro'])} |"
            )
        else:
            measured_table.append(
                f"| {size} | No medido en hardware | — | — | — | — | — | — | — | — |"
            )
    physical_by_model = {row["model_id"]: row for row in physical_rows}
    physics_table = [
        "| Qubits | Layout físico | 2Q gates/circuito (media) | Profundidad máx. | Readout error medio | Error CZ medio en ruta | Runtime (s) | RU real |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size in MODEL_SIZES:
        row = physical_by_model[f"Q{size}_50"]
        if size not in MEASURED_SIZES:
            physics_table.append(f"| {size} | No ejecutado | — | — | — | — | — | — |")
            continue
        layout = ",".join(str(q) for q in row["physical_layout"])
        physics_table.append(
            f"| {size} | `{layout}` | {row['mean_two_qubit_gates_per_circuit']:.1f} "
            f"| {row['max_compiled_depth']} "
            f"| {_format_metric(row['mean_readout_error'])} "
            f"| {_format_metric(row['mean_CZ_error_on_consecutive_layout_edges'])} "
            f"| {row['runtime_seconds']:.0f} | {row['account_RU_delta']:.6f} |"
        )
    significant_trends = [
        row["metric"]
        for row in trend_rows
        if row["simultaneous_ci95_low"] > 0
    ]
    stability_all = [
        row
        for row in stability_rows
        if row["class_id"] == "ALL"
    ]
    stability_text = ", ".join(
        f"Q{row['qubits']}: {row['mean_nominal_prediction_stability']:.1%}"
        for row in stability_all
    )
    quality_text = "\n".join(
        f"- {row['quality_variable']} vs {row['metric']}: Spearman "
        f"rho={_format_metric(row['spearman_rho'])} (n={row['architectures']})."
        for row in quality_correlations
        if row["metric"] == "balanced_accuracy"
    )
    files_text = "\n".join(f"- `{name}`" for name in generated_files)
    hash_rows = "\n".join(
        f"| `{name}` | `{digest}` |" for name, digest in sorted(source_hashes.items())
    )
    pairwise_ba = [
        row
        for row in pairwise_rows
        if row["metric"] == "balanced_accuracy"
        and row["holm_adjusted_permutation_p"] is not None
    ]
    corrected_ba = [
        row
        for row in pairwise_ba
        if row["holm_adjusted_permutation_p"] < 0.05
    ]
    return "\n".join(
        [
            "# QNIM physical scaling: análisis multimétrico Q8–Q32",
            "",
            "## Resumen ejecutivo",
            "",
            "- Datos físicos solamente para los tamaños ejecutados en IBM Marrakesh; no se incorporaron predicciones Aer/MPS en las métricas de este informe.",
            "- Q8, Q10, Q12, Q14, Q16, Q18 y Q20 usan las mismas 260 filas VALIDATION, 20 por clase, y las mismas etiquetas. Q24 y Q32 no tienen resultados físicos y aparecen como no medidos, no como ceros.",
            "- TEST no fue leído ni accedido; no se enviaron jobs ni se modificaron checkpoints.",
            f"- Mejor valor observado entre los tamaños medidos: {best_text}. Son máximos descriptivos de esta selección exploratoria.",
            f"- Balance por clase depende del criterio: Q{most_even[1:].split('_')[0]} tiene la menor SD de recall "
            f"({class_recall_std[most_even]:.4f}) pero recall mínimo {class_recall_min[most_even]:.3f}; "
            f"Q20 tiene el recall mínimo más alto ({class_recall_min['Q20_50']:.3f}) y mayor balanced accuracy. "
            "No hay un ganador que domine ambos criterios.",
            f"- De Q8 a Q20, el recall aumentó en clases {improved}, bajó en {worsened} y no cambió en {flat}; el comportamiento por clase no es uniforme.",
            "- No se puede determinar saturación a partir de Q20 porque Q24/Q32 no fueron medidos. Las métricas observadas hasta Q20 no establecen por sí solas una relación causal con el número de qubits.",
            "",
            "## Protocolo y procedencia",
            "",
            "- Backend: IBM Marrakesh (`ibm_marrakesh`), instancia `open-instance`; 780 PUBs y 99.840 shots por modelo medido.",
            f"- Total físico archivado: {resource_totals['jobs_completed']} jobs, {resource_totals['pubs']:,} PUBs, {resource_totals['shots']:,} shots, "
            f"{resource_totals['runtime_seconds']:.0f} segundos Runtime y {resource_totals['account_RU_delta']:.6f} RU.",
            "- Las probabilidades físicas proceden de reconstruir los observables de los conteos crudos y aplicar los readouts MLP congelados; los hashes de predicciones, conteos y checkpoints se verificaron. No se usaron las columnas Aer/MPS.",
            "- Probabilidades softmax: ROC-AUC OvR macro, PR-AUC macro como average precision no interpolada, log loss, Brier y ECE se calculan solo para Q8–Q20. ECE usa 10 intervalos equiespaciados; se informa ECE top-label y macro one-vs-rest. Las probabilidades del readout no se presumen calibradas.",
            "- Accuracy, BA, precision/recall/F1 macro y ponderadas, MCC y kappa se calculan de las etiquetas argmax físicas. Con 13 clases equilibradas, weighted y macro coinciden en recall/F1 cuando los soportes son iguales.",
            "- Intervalos de confianza: bootstrap pareado y estratificado por clase, con 2.000 réplicas y semilla 20261129. Las mismas filas remuestreadas se aplican a todos los tamaños.",
            "- Para diferencias pareadas se guardan IC bootstrap marginales y una banda simultánea max-|T| con control familiar del 95% sobre métricas y pares de tamaños. Para las 21 comparaciones de BA primaria también se ejecutó una permutación pareada por intercambio de predicciones (9.999 réplicas) y corrección Holm.",
            "- Las tendencias son pendientes lineales descriptivas de los 7 puntos físicos Q8–Q20; sus IC simultáneos max-|T| abarcan las métricas reportadas. Tendencias con límite inferior simultáneo mayor que cero: "
            + (", ".join(significant_trends) if significant_trends else "ninguna")
            + ". No se extrapola a Q24/Q32.",
            "",
            "## Resultados por arquitectura",
            "",
            *measured_table,
            "",
            "La tabla completa con todas las métricas e IC95% está en `QNIM_MULTIMETRIC_RESULTS.csv`; métricas por clase y las matrices están en los CSV dedicados.",
            "",
            "## Análisis físico",
            "",
            *physics_table,
            "",
            "- Las distribuciones de expectativas X/Y/Z y correlaciones de vecino más cercano XX/YY/ZZ se resumen con media, desviación, cuantiles y error estándar de shot. El CSV también incluye correlaciones Pearson entre expectativas de qubits a través de los 260 ejemplos; esto no equivale por sí mismo a demostrar entrelazamiento.",
            "- La estabilidad de predicción se estimó con remuestreo multinomial de los 128 resultados de cada PUB, pasando cada réplica por el readout congelado. Fracción de réplicas que conserva la predicción nominal: "
            + stability_text
            + ". Es incertidumbre de shots condicionada a los conteos observados, no replicación independiente del experimento.",
            "- Relación exploratoria entre calibración/medición y BA:",
            quality_text or "- No se pudo calcular una relación descriptiva.",
            "- Solo hay siete arquitecturas medidas, y cambian simultáneamente layout, dimensión PCA, parámetros y tamaño del readout; las correlaciones no son evidencia causal.",
            "",
            "## Respuestas multimétricas",
            "",
            f"- Mejor accuracy: Q{best_for['accuracy'][1:].split('_')[0]}.",
            f"- Mejor balanced accuracy: Q{best_for['balanced_accuracy'][1:].split('_')[0]}.",
            f"- Mejor macro-F1: Q{best_for['macro_f1'][1:].split('_')[0]}.",
            f"- Mejor MCC: Q{best_for['matthews_correlation_coefficient'][1:].split('_')[0]}.",
            f"- Clases con trade-off Q8→Q20: mejoran {len(improved)}, empeoran {len(worsened)}, iguales {len(flat)}.",
            "- Saturación: indeterminada; faltan mediciones Q24/Q32.",
            "- Mejora global: no se declara a partir de máximos aislados. La lectura conjunta debe considerar los IC y comparaciones simultáneas; la validación reutilizada es exploratoria.",
            "- Las pendientes positivas de log loss y ECE representan más pérdida y peor calibración, respectivamente; no son mejoras. El aumento de qubits no mejora todas las métricas simultáneamente.",
            "- Comparaciones de BA con p ajustado Holm < 0,05: "
            + (
                ", ".join(
                    f"Q{row['qubits_a']}→Q{row['qubits_b']}"
                    for row in corrected_ba
                )
                if corrected_ba
                else "ninguna"
            )
            + ".",
            "",
            "## Limitaciones",
            "",
            "- Una sola semilla de entrenamiento (42): no se cuantifica variabilidad entre entrenamientos.",
            "- VALIDATION se reutilizó en estudios exploratorios anteriores; estos intervalos no son confirmación independiente ni sustituyen TEST.",
            "- Q24 y Q32 fueron preparados/compilados, pero no ejecutados; no se les asignan métricas físicas ni probabilidades.",
            "- No se atribuye causalmente el rendimiento a los qubits: también cambian componentes PCA, dimensiones de lectura, parámetros entrenables y layouts. Las calibraciones fueron capturadas en ventanas distintas.",
            "- La calibración y los observables son indicadores físicos descriptivos; no se aplicó mitigación de lectura ni se hicieron nuevas mediciones.",
            "",
            "## Gráficas y artefactos",
            "",
            files_text,
            "",
            "## Integridad de los datos fuente",
            "",
            "| Artefacto fuente | SHA-256 |",
            "|---|---|",
            hash_rows,
            "",
            "El manifiesto `QNIM_MULTIMETRIC_INTEGRITY.json` contiene también hashes de cada artefacto generado.",
            "",
        ]
    )


def run_analysis() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing multimetric output: {OUTPUT_DIR}"
        )

    predictions_path = EXTENSION_DIR / "QNIM_SCALING_PREDICTIONS.csv"
    results_path = EXTENSION_DIR / "QNIM_SCALING_RESULTS.csv"
    old_stats_path = INTEGER_DIR / "QNIM_SCALING_STATISTICS.json"
    extension_stats_path = EXTENSION_DIR / "QNIM_SCALING_STATISTICS.json"
    model_manifest_path = EXTENSION_DIR / "QNIM_SCALING_MODEL_MANIFEST.json"
    integer_resource_path, extension_resource_path = RESOURCE_FILES

    old_stats = _json(old_stats_path)
    extension_stats = _json(extension_stats_path)
    model_manifest = _json(model_manifest_path)
    if (
        old_stats.get("test_accessed") is not False
        or extension_stats.get("test_accessed") is not False
        or model_manifest.get("test_accessed") is not False
    ):
        raise ValueError("Source campaign does not certify TEST exclusion")
    if old_stats.get("dataset_id") != extension_stats.get("dataset_id"):
        raise ValueError("Historical and extension dataset IDs do not match")
    selection = model_manifest.get("validation_selection", {})
    if isinstance(selection, dict) and selection.get("examples") not in (None, 260):
        raise ValueError("Unexpected validation selection size")
    if isinstance(selection, list) and len(selection) not in (0, 260):
        raise ValueError("Unexpected validation selection size")

    result_rows, _ = _read_csv(results_path)
    result_by_model = {row["model_id"]: row for row in result_rows}
    if not set(f"Q{size}_50" for size in MODEL_SIZES).issubset(result_by_model):
        raise ValueError("Combined scaling results omit a requested architecture")
    prediction_rows, _ = _read_csv(predictions_path)
    prediction_by_model: dict[str, list[dict[str, str]]] = {
        f"Q{size}_50": [] for size in MODEL_SIZES
    }
    for row in prediction_rows:
        if row["model_id"] in prediction_by_model:
            prediction_by_model[row["model_id"]].append(row)

    labels: np.ndarray | None = None
    example_ids: list[str] = []
    validation_rows: list[int] = []
    probabilities_by_model: dict[str, np.ndarray] = {}
    predictions_by_model: dict[str, np.ndarray] = {}
    label_rows_by_model: dict[str, np.ndarray] = {}
    for size in MODEL_SIZES:
        model_id = f"Q{size}_50"
        rows = sorted(
            prediction_by_model[model_id], key=lambda row: int(row["validation_row"])
        )
        if len(rows) != 260:
            raise ValueError(f"{model_id} does not contain 260 validation rows")
        model_labels = np.asarray([int(row["true_label"]) for row in rows])
        model_ids = [row["example_id"] for row in rows]
        model_validation_rows = [int(row["validation_row"]) for row in rows]
        if labels is None:
            labels = model_labels
            example_ids = model_ids
            validation_rows = model_validation_rows
        elif (
            not np.array_equal(labels, model_labels)
            or example_ids != model_ids
            or validation_rows != model_validation_rows
        ):
            raise ValueError("Architectures do not use identical validation examples")
        if not np.array_equal(np.bincount(model_labels, minlength=N_CLASSES), [20] * N_CLASSES):
            raise ValueError("Validation selection is not balanced at 20 per class")
        label_rows_by_model[model_id] = model_labels
        if size in MEASURED_SIZES:
            class_columns = [
                f"physical_probability_class_{class_id:02d}"
                for class_id in range(N_CLASSES)
            ]
            if any(not row["physical_predicted_label"] for row in rows):
                raise ValueError(f"{model_id} has missing physical predictions")
            probabilities = np.asarray(
                [[float(row[column]) for column in class_columns] for row in rows],
                dtype=np.float64,
            )
            predictions = np.asarray(
                [int(row["physical_predicted_label"]) for row in rows]
            )
            if (
                not np.isfinite(probabilities).all()
                or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
                or not np.array_equal(probabilities.argmax(axis=1), predictions)
                or result_by_model[model_id]["physical_status"] != "RESULTS_AVAILABLE"
            ):
                raise ValueError(f"{model_id} physical prediction integrity failed")
            probabilities_by_model[model_id] = probabilities
            predictions_by_model[model_id] = predictions
        else:
            if any(row["physical_predicted_label"] for row in rows):
                raise ValueError(f"{model_id} unexpectedly contains physical predictions")
            physical_probability_columns = [
                f"physical_probability_class_{class_id:02d}"
                for class_id in range(N_CLASSES)
            ]
            if any(row[column] for row in rows for column in physical_probability_columns):
                raise ValueError(f"{model_id} unexpectedly contains physical probabilities")

    assert labels is not None
    labels_by_row = {
        row: int(label) for row, label in zip(validation_rows, labels)
    }
    example_ids_by_row = {
        row: example_id for row, example_id in zip(validation_rows, example_ids)
    }
    raw_integrity = {}
    for source_stats in (old_stats, extension_stats):
        raw_integrity.update(source_stats.get("physical_raw_count_integrity", {}))
    results_models = extension_stats["models"]
    physical_rows = []
    observables_rows = []
    qubit_correlation_rows = []
    observables_by_model: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    feature_distributions_by_model = {}
    raw_counts_by_model = {}
    calibration_rows = []
    checkpoint_hashes: dict[str, str] = {}
    raw_hashes: dict[str, str] = {}
    input_paths = [
        Path(__file__),
        predictions_path,
        results_path,
        old_stats_path,
        extension_stats_path,
        model_manifest_path,
        integer_resource_path,
        extension_resource_path,
    ]
    for size in MODEL_SIZES:
        model_id = f"Q{size}_50"
        model_result = result_by_model[model_id]
        model_stats = results_models[model_id]
        model_id_size = int(model_result["qubits"])
        if model_id_size != size:
            raise ValueError(f"{model_id} result register size mismatch")
        checkpoint_dir = (
            EXTENSION_DIR / "checkpoints"
            if size >= 18
            else INTEGER_DIR / "checkpoints"
        )
        checkpoint_path = checkpoint_dir / model_id / "model_state.npz"
        actual_checkpoint_hash = _sha256(checkpoint_path)
        if actual_checkpoint_hash != model_result["checkpoint_sha256"]:
            raise ValueError(f"{model_id} checkpoint hash mismatch")
        checkpoint_hashes[model_id] = actual_checkpoint_hash
        input_paths.append(checkpoint_path)
        complexity = model_stats["compiled_circuit_complexity"]
        layout = list(complexity.get("layout", []))
        calibration = {}
        if size in MEASURED_SIZES:
            raw_path = RAW_COUNTS[model_id]
            integrity = raw_integrity[model_id]
            expected_hash = integrity.get("raw_counts_sha256", integrity.get("sha256"))
            if not expected_hash or not raw_path.is_file():
                raise FileNotFoundError(raw_path)
            raw_hashes[model_id] = expected_hash
            input_paths.append(raw_path)
            snapshot_path = CALIBRATION_SNAPSHOTS[model_id]
            input_paths.append(snapshot_path)
            calibration = _calibration_data(model_id, model_stats, snapshot_path)
            (
                counts_by_row_basis,
                new_observables,
                new_qubit_correlations,
                obs_values,
                feature_distributions,
            ) = (
                _observables_for_model(
                    model_id,
                    size,
                    raw_path,
                    expected_hash,
                    result_by_model[model_id]["physical_job_id"],
                    labels_by_row,
                    example_ids_by_row,
                )
            )
            observables_rows.extend(new_observables)
            qubit_correlation_rows.extend(new_qubit_correlations)
            observables_by_model[model_id] = obs_values
            feature_distributions_by_model[model_id] = feature_distributions
            raw_counts_by_model[model_id] = raw_path
            weights_state = np.load(checkpoint_path, allow_pickle=False)
            state = {key: np.array(weights_state[key]) for key in weights_state.files}
            weights_state.close()
            rebuilt_features = np.asarray(
                [
                    counts_to_readout(
                        {
                            basis: counts_by_row_basis[(row, basis)]
                            for basis in READOUT_BASES
                        },
                        size,
                    )
                    for row in validation_rows
                ],
                dtype=np.float64,
            )
            rebuilt_probabilities = _head_probabilities(
                rebuilt_features, tuple(state[key] for key in ("W1", "b1", "W2", "b2"))
            )
            if not np.allclose(
                rebuilt_probabilities,
                probabilities_by_model[model_id],
                atol=1e-8,
                rtol=1e-7,
            ):
                raise ValueError(f"{model_id} raw counts do not reproduce predictions")
            calibration_rows.append(calibration)
        physical_rows.append(
            {
                "model_id": model_id,
                "qubits": size,
                "measurement_status": model_result["physical_status"],
                "physical_job_id": model_result["physical_job_id"],
                "physical_qubits_used": size if size in MEASURED_SIZES else None,
                "physical_layout": layout if size in MEASURED_SIZES else [],
                "compiled_layout": layout,
                "pca_components": int(model_result["pca_components"]),
                "total_trainable_parameters": int(
                    model_result["total_trainable_parameters"]
                ),
                "readout_features": int(model_result["readout_features"]),
                "readout_hidden_size": int(model_result["readout_hidden_size"]),
                "logical_depth": int(model_result["logical_depth"]),
                "mean_compiled_depth": float(complexity["mean_depth"]),
                "max_compiled_depth": int(complexity["max_depth"]),
                "mean_two_qubit_gates_per_circuit": float(
                    complexity["mean_two_qubit_gates_per_circuit"]
                ),
                "max_two_qubit_gates_per_circuit": int(
                    complexity["max_two_qubit_gates_per_circuit"]
                ),
                "entanglement": str(model_result["entanglement"]),
                "seed": int(model_result["seed"]),
                "checkpoint_sha256": actual_checkpoint_hash,
                "mean_readout_error": calibration.get("mean_readout_error"),
                "max_readout_error": calibration.get("max_readout_error"),
                "mean_T1_us": calibration.get("mean_T1_us"),
                "mean_T2_us": calibration.get("mean_T2_us"),
                "mean_CZ_error_on_consecutive_layout_edges": calibration.get(
                    "mean_CZ_error_on_consecutive_layout_edges"
                ),
                "calibration_snapshot": calibration.get("calibration_snapshot"),
                "calibration_snapshot_sha256": calibration.get(
                    "calibration_snapshot_sha256"
                ),
            }
        )

    bootstrap_indices = _stratified_bootstrap_indices(
        labels, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
    )
    bootstrap_values: dict[str, dict[str, np.ndarray]] = {}
    bootstrap_classes: dict[str, dict[str, np.ndarray]] = {}
    observed_metrics: dict[str, dict[str, float]] = {}
    observed_classes: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, dict[str, Any]] = {}
    reliability_rows = []
    per_class_rows = []
    confusion_rows = []
    bootstrap_summary_rows = []

    for size in MEASURED_SIZES:
        model_id = f"Q{size}_50"
        probabilities = probabilities_by_model[model_id]
        metrics, class_metrics = _classification_metrics(labels, probabilities)
        observed_metrics[model_id] = metrics
        observed_classes[model_id] = class_metrics
        bootstrap_values[model_id] = {
            name: np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
            for name in METRIC_NAMES
        }
        bootstrap_classes[model_id] = {
            name: np.empty((BOOTSTRAP_REPLICATES, N_CLASSES), dtype=np.float64)
            for name in CLASS_METRICS
        }
        for replicate, indices in enumerate(bootstrap_indices):
            replicate_metrics, replicate_classes = _classification_metrics(
                labels[indices], probabilities[indices]
            )
            for name in METRIC_NAMES:
                bootstrap_values[model_id][name][replicate] = replicate_metrics[name]
            for name in CLASS_METRICS:
                bootstrap_classes[model_id][name][replicate] = replicate_classes[name]
        reliability_rows.extend(
            _reliability_rows(model_id, size, labels, probabilities)
        )
        summary_row = {
            "model_id": model_id,
            "qubits": size,
            "measurement_status": "RESULTS_AVAILABLE",
            "physical_job_id": result_by_model[model_id]["physical_job_id"],
            "physical_pubs": int(result_by_model[model_id]["physical_pubs"]),
            "physical_shots": int(result_by_model[model_id]["physical_shots"]),
            "checkpoint_sha256": result_by_model[model_id]["checkpoint_sha256"],
        }
        for name, value in metrics.items():
            low, high = np.quantile(
                bootstrap_values[model_id][name], [0.025, 0.975]
            )
            summary_row[name] = float(value)
            summary_row[f"{name}_ci95_low"] = float(low)
            summary_row[f"{name}_ci95_high"] = float(high)
            bootstrap_summary_rows.append(
                {
                    "model_id": model_id,
                    "qubits": size,
                    "metric": name,
                    "estimate": float(value),
                    "ci95_low": float(low),
                    "ci95_high": float(high),
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )
        summary[model_id] = summary_row
        matrix = np.bincount(
            labels * N_CLASSES + probabilities.argmax(axis=1),
            minlength=N_CLASSES * N_CLASSES,
        ).reshape(N_CLASSES, N_CLASSES)
        for true_class in range(N_CLASSES):
            for predicted_class in range(N_CLASSES):
                confusion_rows.append(
                    {
                        "model_id": model_id,
                        "qubits": size,
                        "true_class": true_class,
                        "predicted_class": predicted_class,
                        "count": int(matrix[true_class, predicted_class]),
                    }
                )
            for metric in CLASS_METRICS:
                values = observed_classes[model_id][metric]
                low, high = np.quantile(
                    bootstrap_classes[model_id][metric][:, true_class],
                    [0.025, 0.975],
                )
                per_class_rows.append(
                    {
                        "model_id": model_id,
                        "qubits": size,
                        "class_id": true_class,
                        "metric": metric,
                        "value": float(values[true_class]),
                        "ci95_low": float(low),
                        "ci95_high": float(high),
                        "support": int(observed_classes[model_id]["support"][true_class]),
                        "true_positive": int(
                            observed_classes[model_id]["true_positive"][true_class]
                        ),
                        "false_positive": int(
                            observed_classes[model_id]["false_positive"][true_class]
                        ),
                        "false_negative": int(
                            observed_classes[model_id]["false_negative"][true_class]
                        ),
                        "true_negative": int(
                            observed_classes[model_id]["true_negative"][true_class]
                        ),
                    }
                )

    for size in (24, 32):
        model_id = f"Q{size}_50"
        summary[model_id] = {
            "model_id": model_id,
            "qubits": size,
            "measurement_status": "NOT_EXECUTED_BUDGET_LIMIT",
            "physical_job_id": "",
            "physical_pubs": None,
            "physical_shots": None,
            "checkpoint_sha256": result_by_model[model_id]["checkpoint_sha256"],
        }
        for name in METRIC_NAMES:
            summary[model_id][name] = None
            summary[model_id][f"{name}_ci95_low"] = None
            summary[model_id][f"{name}_ci95_high"] = None

    pair_records = []
    pair_bootstrap_differences: dict[str, list[np.ndarray]] = {
        name: [] for name in METRIC_NAMES
    }
    pair_meta = []
    for index_a, size_a in enumerate(MEASURED_SIZES):
        model_a = f"Q{size_a}_50"
        for size_b in MEASURED_SIZES[index_a + 1 :]:
            model_b = f"Q{size_b}_50"
            for metric in METRIC_NAMES:
                delta = (
                    bootstrap_values[model_b][metric]
                    - bootstrap_values[model_a][metric]
                )
                pair_bootstrap_differences[metric].append(delta)
                estimate = observed_metrics[model_b][metric] - observed_metrics[model_a][metric]
                low, high = np.quantile(delta, [0.025, 0.975])
                pair_records.append(
                    {
                        "model_a": model_a,
                        "qubits_a": size_a,
                        "model_b": model_b,
                        "qubits_b": size_b,
                        "metric": metric,
                        "delta_b_minus_a": float(estimate),
                        "bootstrap_ci95_low": float(low),
                        "bootstrap_ci95_high": float(high),
                        "bootstrap_ci95_simultaneous_all_metrics_low": None,
                        "bootstrap_ci95_simultaneous_all_metrics_high": None,
                        "paired_permutation_p": None,
                        "holm_adjusted_permutation_p": None,
                    }
                )
            pair_meta.append((model_a, size_a, model_b, size_b))

    all_differences = np.stack(
        [
            np.stack(pair_bootstrap_differences[name], axis=1)
            for name in METRIC_NAMES
        ],
        axis=2,
    )
    observed_differences = np.asarray(
        [
            [
                observed_metrics[model_b][metric]
                - observed_metrics[model_a][metric]
                for model_a, _, model_b, _ in pair_meta
            ]
            for metric in METRIC_NAMES
        ],
        dtype=np.float64,
    )
    diff_standard_errors = all_differences.std(axis=0, ddof=1)
    centered_differences = all_differences - observed_differences.T[np.newaxis, :, :]
    standardized = np.divide(
        centered_differences,
        diff_standard_errors[np.newaxis, :, :],
        out=np.zeros_like(centered_differences),
        where=diff_standard_errors[np.newaxis, :, :] > 0,
    )
    pairwise_critical = float(
        np.quantile(np.max(np.abs(standardized), axis=(1, 2)), 0.95)
    )
    raw_pairwise_p = []
    ba_pairwise_indices = []
    for pair_index, (model_a, size_a, model_b, size_b) in enumerate(pair_meta):
        for metric_index, metric in enumerate(METRIC_NAMES):
            row_index = pair_index * len(METRIC_NAMES) + metric_index
            row = pair_records[row_index]
            estimate = observed_differences[metric_index, pair_index]
            se = diff_standard_errors[pair_index, metric_index]
            row["bootstrap_ci95_simultaneous_all_metrics_low"] = float(
                estimate - pairwise_critical * se
            )
            row["bootstrap_ci95_simultaneous_all_metrics_high"] = float(
                estimate + pairwise_critical * se
            )
            if metric == "balanced_accuracy":
                p_value = _paired_balanced_accuracy_permutation(
                    labels,
                    predictions_by_model[model_a],
                    predictions_by_model[model_b],
                    PERMUTATION_REPLICATES,
                    PERMUTATION_SEED + pair_index,
                )
                row["paired_permutation_p"] = p_value
                raw_pairwise_p.append(p_value)
                ba_pairwise_indices.append(row_index)
    holm_values = _holm_adjust(raw_pairwise_p)
    for row_index, adjusted in zip(ba_pairwise_indices, holm_values):
        pair_records[row_index]["holm_adjusted_permutation_p"] = adjusted

    trend_records = []
    trend_bootstrap = np.empty((BOOTSTRAP_REPLICATES, len(METRIC_NAMES)))
    x = np.asarray(MEASURED_SIZES, dtype=np.float64)
    centered_x = x - x.mean()
    denominator = float(np.dot(centered_x, centered_x))
    observed_slopes = np.empty(len(METRIC_NAMES))
    for metric_index, metric in enumerate(METRIC_NAMES):
        point_values = np.asarray(
            [observed_metrics[f"Q{size}_50"][metric] for size in MEASURED_SIZES]
        )
        bootstrap_matrix = np.column_stack(
            [
                bootstrap_values[f"Q{size}_50"][metric]
                for size in MEASURED_SIZES
            ]
        )
        observed_slopes[metric_index] = float(
            np.dot(centered_x, point_values) / denominator
        )
        trend_bootstrap[:, metric_index] = (
            bootstrap_matrix @ centered_x
        ) / denominator
    trend_standard_errors = trend_bootstrap.std(axis=0, ddof=1)
    trend_standardized = np.divide(
        trend_bootstrap - observed_slopes[np.newaxis, :],
        trend_standard_errors[np.newaxis, :],
        out=np.zeros_like(trend_bootstrap),
        where=trend_standard_errors[np.newaxis, :] > 0,
    )
    trend_critical = float(
        np.quantile(np.max(np.abs(trend_standardized), axis=1), 0.95)
    )
    for metric_index, metric in enumerate(METRIC_NAMES):
        low, high = np.quantile(trend_bootstrap[:, metric_index], [0.025, 0.975])
        trend_records.append(
            {
                "metric": metric,
                "slope_per_qubit": float(observed_slopes[metric_index]),
                "bootstrap_ci95_low": float(low),
                "bootstrap_ci95_high": float(high),
                "simultaneous_ci95_low": float(
                    observed_slopes[metric_index]
                    - trend_critical * trend_standard_errors[metric_index]
                ),
                "simultaneous_ci95_high": float(
                    observed_slopes[metric_index]
                    + trend_critical * trend_standard_errors[metric_index]
                ),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
            }
        )

    stability_example_rows = []
    stability_summary_rows = []
    for size in MEASURED_SIZES:
        model_id = f"Q{size}_50"
        checkpoint_path = (
            EXTENSION_DIR / "checkpoints" / model_id / "model_state.npz"
            if size >= 18
            else INTEGER_DIR / "checkpoints" / model_id / "model_state.npz"
        )
        with np.load(checkpoint_path, allow_pickle=False) as archive:
            state = {key: np.array(archive[key]) for key in archive.files}
        examples, summaries = _shot_prediction_stability(
            model_id,
            size,
            labels,
            predictions_by_model[model_id],
            example_ids,
            feature_distributions_by_model[model_id],
            state,
        )
        stability_example_rows.extend(examples)
        stability_summary_rows.extend(summaries)

    resources, resource_totals = _resource_rows()
    resource_by_model = {row["model_id"]: row for row in resources}
    physical_by_model = {row["model_id"]: row for row in physical_rows}
    for row in physical_rows:
        row.update(
            {
                "runtime_seconds": resource_by_model[row["model_id"]]["runtime_seconds"],
                "account_RU_delta": resource_by_model[row["model_id"]]["account_RU_delta"],
                "physical_shots": resource_by_model[row["model_id"]]["shots"],
            }
        )
    for row in resources:
        row["checkpoint_sha256"] = result_by_model[row["model_id"]]["checkpoint_sha256"]

    quality_correlations = []
    for quality_key in (
        "mean_readout_error",
        "mean_CZ_error_on_consecutive_layout_edges",
        "mean_two_qubit_gates_per_circuit",
    ):
        xs = np.asarray(
            [
                physical_by_model[f"Q{size}_50"].get(quality_key)
                for size in MEASURED_SIZES
            ],
            dtype=np.float64,
        )
        if not np.isfinite(xs).all():
            continue
        for metric in (
            "balanced_accuracy",
            "accuracy",
            "macro_f1",
            "matthews_correlation_coefficient",
        ):
            ys = np.asarray(
                [observed_metrics[f"Q{size}_50"][metric] for size in MEASURED_SIZES]
            )
            correlation = float(spearmanr(xs, ys).statistic)
            quality_correlations.append(
                {
                    "quality_variable": quality_key,
                    "metric": metric,
                    "spearman_rho": _finite_or_none(correlation),
                    "architectures": len(MEASURED_SIZES),
                    "interpretation": "exploratory descriptive association; not causal",
                }
            )

    # Keep source paths and digests relative to the repository for reproducibility.
    source_hashes = {
        path.relative_to(ROOT).as_posix(): _sha256(path)
        for path in sorted(set(input_paths))
    }
    source_hashes.update(
        {
            path.relative_to(ROOT).as_posix(): _sha256(path)
            for path in RESOURCE_FILES
        }
    )
    for path in (
        INTEGER_DIR / "QNIM_SCALING_CALIBRATION.json",
        EXTENSION_DIR / "QNIM_SCALING_CALIBRATION.json",
        EXTENSION_DIR / "QNIM_SCALING_MODEL_MANIFEST.json",
    ):
        if path.is_file():
            source_hashes[path.relative_to(ROOT).as_posix()] = _sha256(path)

    OUTPUT_DIR.mkdir(parents=True)
    generated_plots = _write_plots(
        summary, per_class_rows, reliability_rows, observables_by_model
    )
    metric_fields = [
        "model_id",
        "qubits",
        "measurement_status",
        "physical_job_id",
        "physical_pubs",
        "physical_shots",
        "checkpoint_sha256",
        *[
            field
            for metric in METRIC_NAMES
            for field in (metric, f"{metric}_ci95_low", f"{metric}_ci95_high")
        ],
    ]
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_RESULTS.csv",
        [summary[f"Q{size}_50"] for size in MODEL_SIZES],
        metric_fields,
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_PER_CLASS.csv",
        per_class_rows,
        [
            "model_id",
            "qubits",
            "class_id",
            "metric",
            "value",
            "ci95_low",
            "ci95_high",
            "support",
            "true_positive",
            "false_positive",
            "false_negative",
            "true_negative",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_CONFUSION_MATRICES.csv",
        confusion_rows,
        ["model_id", "qubits", "true_class", "predicted_class", "count"],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_PAIRWISE_DIFFERENCES.csv",
        pair_records,
        [
            "model_a",
            "qubits_a",
            "model_b",
            "qubits_b",
            "metric",
            "delta_b_minus_a",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
            "bootstrap_ci95_simultaneous_all_metrics_low",
            "bootstrap_ci95_simultaneous_all_metrics_high",
            "paired_permutation_p",
            "holm_adjusted_permutation_p",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_TRENDS.csv",
        trend_records,
        [
            "metric",
            "slope_per_qubit",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
            "simultaneous_ci95_low",
            "simultaneous_ci95_high",
            "bootstrap_replicates",
            "bootstrap_seed",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_RELIABILITY_CURVES.csv",
        reliability_rows,
        [
            "model_id",
            "qubits",
            "curve_type",
            "class_id",
            "bin_id",
            "sample_count",
            "mean_predicted_probability",
            "observed_positive_fraction",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_OBSERVABLE_SUMMARY.csv",
        observables_rows,
        [
            "model_id",
            "qubits",
            "basis",
            "observable_type",
            "number_of_expectations",
            "mean",
            "standard_deviation",
            "mean_absolute_value",
            "p05",
            "median",
            "p95",
            "minimum",
            "maximum",
            "mean_single_pub_shot_standard_error",
            "p95_single_pub_shot_standard_error",
            "mean_adjacent_qubit_expectation_correlation",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_QUBIT_CORRELATIONS.csv",
        qubit_correlation_rows,
        [
            "model_id",
            "qubits",
            "basis",
            "qubit_a",
            "qubit_b",
            "pearson_correlation_across_validation_examples",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_PREDICTION_STABILITY.csv",
        stability_example_rows,
        [
            "model_id",
            "qubits",
            "example_id",
            "true_class",
            "nominal_physical_prediction",
            "modal_shot_resample_prediction",
            "nominal_prediction_stability",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_PREDICTION_STABILITY_SUMMARY.csv",
        stability_summary_rows,
        [
            "model_id",
            "qubits",
            "class_id",
            "examples",
            "mean_nominal_prediction_stability",
            "median_nominal_prediction_stability",
            "p05_nominal_prediction_stability",
            "p95_nominal_prediction_stability",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_PHYSICAL_RESOURCES.csv",
        resources,
        [
            "model_id",
            "qubits",
            "source",
            "job_id",
            "runtime_seconds",
            "runtime_usage_seconds",
            "account_RU_delta",
            "pubs",
            "shots",
            "checkpoint_sha256",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_PHYSICAL_CONFIGURATION.csv",
        physical_rows,
        [
            "model_id",
            "qubits",
            "measurement_status",
            "physical_job_id",
            "physical_qubits_used",
            "physical_layout",
            "compiled_layout",
            "pca_components",
            "total_trainable_parameters",
            "readout_features",
            "readout_hidden_size",
            "logical_depth",
            "mean_compiled_depth",
            "max_compiled_depth",
            "mean_two_qubit_gates_per_circuit",
            "max_two_qubit_gates_per_circuit",
            "entanglement",
            "seed",
            "checkpoint_sha256",
            "mean_readout_error",
            "max_readout_error",
            "mean_T1_us",
            "mean_T2_us",
            "mean_CZ_error_on_consecutive_layout_edges",
            "calibration_snapshot",
            "calibration_snapshot_sha256",
            "runtime_seconds",
            "account_RU_delta",
            "physical_shots",
        ],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_MULTIMETRIC_PHYSICAL_QUALITY_CORRELATIONS.csv",
        quality_correlations,
        [
            "quality_variable",
            "metric",
            "spearman_rho",
            "architectures",
            "interpretation",
        ],
    )

    summary_payload = {
        "analysis": "physical-only QNIM multimetric scaling",
        "backend": "ibm_marrakesh",
        "instance": "open-instance",
        "dataset_id": extension_stats["dataset_id"],
        "measured_models": [f"Q{size}_50" for size in MEASURED_SIZES],
        "not_measured_models": ["Q24_50", "Q32_50"],
        "examples": int(labels.size),
        "examples_per_class": 20,
        "classes": N_CLASSES,
        "jobs_submitted": False,
        "test_accessed": False,
        "probabilities_source": "physical raw counts plus verified frozen readout checkpoint",
        "aer_mps_used_for_physical_metrics": False,
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "stratified_by_class": True,
            "same_resample_for_all_models": True,
            "global_pairwise_max_t_critical_value": pairwise_critical,
            "global_trend_max_t_critical_value": trend_critical,
        },
        "paired_balanced_accuracy_permutation": {
            "replicates": PERMUTATION_REPLICATES,
            "seed": PERMUTATION_SEED,
            "holm_corrected_across_21_pairs": True,
        },
        "shot_prediction_stability": {
            "replicates": SHOT_BOOTSTRAP_REPLICATES,
            "seed_base": SHOT_BOOTSTRAP_SEED,
            "method": "multinomial resampling within each observed PUB count distribution",
        },
        "physical_resource_totals": resource_totals,
        "source_artifact_hashes": source_hashes,
        "test_accessed_certification": {
            "historical_campaign": old_stats["test_accessed"],
            "combined_campaign": extension_stats["test_accessed"],
            "model_manifest": model_manifest["test_accessed"],
        },
    }
    _write_json(OUTPUT_DIR / "QNIM_MULTIMETRIC_STATISTICS.json", summary_payload)
    report = _build_report(
        summary,
        per_class_rows,
        pair_records,
        trend_records,
        stability_summary_rows,
        physical_rows,
        resource_totals,
        quality_correlations,
        source_hashes,
        generated_plots
        + [
            "QNIM_MULTIMETRIC_RESULTS.csv",
            "QNIM_MULTIMETRIC_PER_CLASS.csv",
            "QNIM_MULTIMETRIC_CONFUSION_MATRICES.csv",
            "QNIM_MULTIMETRIC_PAIRWISE_DIFFERENCES.csv",
            "QNIM_MULTIMETRIC_TRENDS.csv",
            "QNIM_MULTIMETRIC_RELIABILITY_CURVES.csv",
            "QNIM_MULTIMETRIC_OBSERVABLE_SUMMARY.csv",
            "QNIM_MULTIMETRIC_QUBIT_CORRELATIONS.csv",
            "QNIM_MULTIMETRIC_PREDICTION_STABILITY.csv",
            "QNIM_MULTIMETRIC_PREDICTION_STABILITY_SUMMARY.csv",
            "QNIM_MULTIMETRIC_PHYSICAL_RESOURCES.csv",
            "QNIM_MULTIMETRIC_PHYSICAL_CONFIGURATION.csv",
            "QNIM_MULTIMETRIC_PHYSICAL_QUALITY_CORRELATIONS.csv",
            "QNIM_MULTIMETRIC_STATISTICS.json",
        ],
    )
    _write_text(OUTPUT_DIR / "QNIM_MULTIMETRIC_REPORT.md", report)
    generated_hashes = {
        path.name: _sha256(path)
        for path in sorted(OUTPUT_DIR.iterdir())
        if path.is_file()
    }
    integrity = {
        "analysis": "physical-only QNIM multimetric scaling",
        "jobs_submitted": False,
        "test_accessed": False,
        "source_artifact_hashes": source_hashes,
        "generated_artifact_hashes": generated_hashes,
    }
    _write_json(OUTPUT_DIR / "QNIM_MULTIMETRIC_INTEGRITY.json", integrity)
    print(
        json.dumps(
            {
                "output_dir": OUTPUT_DIR.relative_to(ROOT).as_posix(),
                "measured_models": [f"Q{size}_50" for size in MEASURED_SIZES],
                "not_measured_models": ["Q24_50", "Q32_50"],
                "physical_resource_totals": resource_totals,
                "outputs": sorted(path.name for path in OUTPUT_DIR.iterdir()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run_analysis()
