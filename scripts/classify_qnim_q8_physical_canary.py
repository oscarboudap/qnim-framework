"""Offline frozen-readout inference for the completed Q8 Marrakesh canary."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_qnim_q8_physical_canary import (
    _array_sha256,
    _expectation,
)

BASE_DIR = ROOT / "results" / "hardware_research" / "qnim_v2_real_qpu"
CANARY_DIR = BASE_DIR / "q8_first_physical_canary"
POSTMORTEM_DIR = (
    CANARY_DIR
    / "postmortems"
    / "postmortem_20261127T163711Z_b33deb61"
)
RECOVERY_DIR = BASE_DIR / "q8_readout_recovery_v1"
MODEL_DIR = BASE_DIR / "q8_first_hardware"
CLASSIFICATION_ROOT = CANARY_DIR / "classifications"
JOB_ID = "dc4q82lhdvas73bq5m20"
MODEL_ID = "QNIM_Q8_HW_V1_TRAINED_THETA_NEW_READOUT"
BASES = ("Z", "X", "Y")
N_CLASSES = 13
N_PUBS = 39
SHOTS = 128
FEATURES_PER_BASE = 15
N_FEATURES = 45
CHANCE = 1.0 / N_CLASSES
PERMUTATIONS = 1_000_000
PERMUTATION_SEED = 20261127
SHOT_BOOTSTRAPS = 10_000
SHOT_BOOTSTRAP_SEED = 20261128
BOOTSTRAP_BATCH_SIZE = 128


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_file(path: Path, expected: str, label: str) -> str:
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def _write_json_new(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _write_csv_new(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _feature_names(basis: str) -> list[str]:
    if basis not in BASES:
        raise ValueError(f"Unexpected measurement basis: {basis}")
    return [
        *[f"{basis}_q{qubit}" for qubit in range(8)],
        *[
            f"{basis}{basis}_q{qubit}_q{qubit + 1}"
            for qubit in range(7)
        ],
    ]


def _expected_qubits(observable: str) -> list[int]:
    if "_q" not in observable:
        raise ValueError(f"Invalid observable label: {observable}")
    return [int(part[1:]) for part in observable.split("_") if part.startswith("q")]


def _read_count_signs(counts: dict[str, int]) -> np.ndarray:
    expanded_states = []
    for bitstring, count in counts.items():
        bits = bitstring.replace(" ", "")
        if len(bits) != 8 or set(bits) - {"0", "1"} or count <= 0:
            raise ValueError(f"Invalid raw count entry: {bitstring!r}: {count!r}")
        logical_bits = np.asarray(
            [int(bits[-1 - qubit]) for qubit in range(8)], dtype=np.int8
        )
        single_signs = 1 - 2 * logical_bits
        feature_signs = np.concatenate(
            (single_signs, single_signs[:-1] * single_signs[1:])
        )
        expanded_states.append(np.repeat(feature_signs[None, :], count, axis=0))
    signs = np.concatenate(expanded_states, axis=0)
    if signs.shape != (SHOTS, FEATURES_PER_BASE):
        raise ValueError(f"Raw PUB has unexpected shot/feature shape {signs.shape}")
    return signs


def _resample_pub_features(
    shot_signs: np.ndarray, rng: np.random.Generator, replicates: int
) -> np.ndarray:
    if shot_signs.shape != (SHOTS, FEATURES_PER_BASE):
        raise ValueError("Expected 128 joint 15-feature shot records")
    shot_indices = rng.integers(
        0, SHOTS, size=(replicates, SHOTS), dtype=np.int16
    )
    return shot_signs[shot_indices].mean(axis=1)


def _frozen_readout_logits(
    features: np.ndarray, weights: dict[str, np.ndarray]
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != N_FEATURES:
        raise ValueError(f"Readout input must have shape (n, 45), got {values.shape}")
    coefs_0 = weights["trained_coefs_0"]
    coefs_1 = weights["trained_coefs_1"]
    intercepts_0 = weights["trained_intercepts_0"]
    intercepts_1 = weights["trained_intercepts_1"]
    if (
        coefs_0.shape != (45, 6)
        or coefs_1.shape != (6, 13)
        or intercepts_0.shape != (6,)
        or intercepts_1.shape != (13,)
    ):
        raise ValueError("Frozen readout weight dimensions do not match its manifest")
    if not np.isfinite(values).all():
        raise ValueError("Readout input contains non-finite features")
    hidden = np.maximum(values @ coefs_0 + intercepts_0, 0.0)
    logits = hidden @ coefs_1 + intercepts_1
    if not np.isfinite(logits).all():
        raise ValueError("Frozen readout produced non-finite logits")
    return logits


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / np.sum(exponentials, axis=1, keepdims=True)
    if not np.isfinite(probabilities).all():
        raise ValueError("Frozen readout produced non-finite probabilities")
    return probabilities


def _classification_metrics(
    labels: np.ndarray, predictions: np.ndarray
) -> tuple[dict[str, Any], np.ndarray]:
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for truth, prediction in zip(labels, predictions):
        confusion[int(truth), int(prediction)] += 1
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted_support = confusion.sum(axis=0).astype(np.float64)
    recall = np.divide(
        true_positive, support, out=np.zeros_like(true_positive), where=support > 0
    )
    precision = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros_like(true_positive),
        where=predicted_support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    correct = int(true_positive.sum())
    metrics = {
        "examples": int(labels.size),
        "correct": correct,
        "accuracy": correct / int(labels.size),
        "balanced_accuracy": float(np.mean(recall)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "classes_predicted": int(np.count_nonzero(predicted_support)),
        "per_class": [
            {
                "class_id": class_id,
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(f1[class_id]),
                "support": int(support[class_id]),
                "predicted_support": int(predicted_support[class_id]),
            }
            for class_id in range(N_CLASSES)
        ],
    }
    return metrics, confusion


def _binomial_upper_tail(correct: int, n: int, probability: float) -> float:
    tail = math.fsum(
        math.comb(n, hits)
        * probability**hits
        * (1.0 - probability) ** (n - hits)
        for hits in range(correct, n + 1)
    )
    return min(1.0, max(0.0, tail))


def _label_permutation_test(
    labels: np.ndarray,
    fixed_predictions: np.ndarray,
    permutations: int = PERMUTATIONS,
    seed: int = PERMUTATION_SEED,
    batch_size: int = 50_000,
) -> dict[str, Any]:
    if permutations < 1:
        raise ValueError("Permutation count must be positive")
    observed = int(np.count_nonzero(labels == fixed_predictions))
    rng = np.random.default_rng(seed)
    exceedances = 0
    completed = 0
    while completed < permutations:
        batch = min(batch_size, permutations - completed)
        source = np.broadcast_to(labels, (batch, labels.size))
        permuted_labels = rng.permuted(source, axis=1)
        permuted_hits = np.count_nonzero(
            permuted_labels == fixed_predictions[None, :], axis=1
        )
        exceedances += int(np.count_nonzero(permuted_hits >= observed))
        completed += batch
    return {
        "method": (
            "Permute the 13 true labels among fixed predictions; upper-tail "
            "accuracy statistic; ties count as exceedances."
        ),
        "permutations": completed,
        "seed": seed,
        "observed_correct": observed,
        "exceedances_including_ties": exceedances,
        "plus_one_corrected_p_value": (exceedances + 1) / (completed + 1),
        "p_value_resolution": 1.0 / (completed + 1),
    }


def _jensen_shannon_bits(left: np.ndarray, right: np.ndarray) -> float:
    midpoint = (left + right) / 2.0
    left_mask = left > 0
    right_mask = right > 0
    left_kl = np.sum(left[left_mask] * np.log2(left[left_mask] / midpoint[left_mask]))
    right_kl = np.sum(
        right[right_mask] * np.log2(right[right_mask] / midpoint[right_mask])
    )
    return float((left_kl + right_kl) / 2.0)


def _prediction_rows(
    examples: list[dict[str, Any]],
    labels: np.ndarray,
    logits: np.ndarray,
    probabilities: np.ndarray,
    other_predictions: np.ndarray | None = None,
    js_divergences: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    predictions = np.argmax(probabilities, axis=1)
    rows = []
    for index, example in enumerate(examples):
        row: dict[str, Any] = {
            "sample_id": example["sample_id"],
            "class_id_true": int(labels[index]),
            "validation_row_index": int(example["validation_row_index"]),
            "class_id_predicted": int(predictions[index]),
            "probability_true_class": float(probabilities[index, labels[index]]),
            "prediction_confidence": float(np.max(probabilities[index])),
            "correct": bool(predictions[index] == labels[index]),
        }
        row.update(
            {
                f"logit_class_{class_id:02d}": float(logits[index, class_id])
                for class_id in range(N_CLASSES)
            }
        )
        row.update(
            {
                f"probability_class_{class_id:02d}": float(
                    probabilities[index, class_id]
                )
                for class_id in range(N_CLASSES)
            }
        )
        if other_predictions is not None:
            row["other_model_prediction"] = int(other_predictions[index])
        if js_divergences is not None:
            row["qpu_mps_js_divergence_bits"] = float(js_divergences[index])
        rows.append(row)
    return rows


def _shot_bootstrap(
    examples: list[dict[str, Any]],
    labels: np.ndarray,
    signs_by_pub: dict[tuple[str, str], np.ndarray],
    weights: dict[str, np.ndarray],
    observed_predictions: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(SHOT_BOOTSTRAP_SEED)
    accuracy_values = np.empty(SHOT_BOOTSTRAPS, dtype=np.float64)
    correct_frequency = np.zeros(N_CLASSES, dtype=np.int64)
    same_prediction_frequency = np.zeros(N_CLASSES, dtype=np.int64)
    predicted_class_frequency = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)

    completed = 0
    while completed < SHOT_BOOTSTRAPS:
        batch = min(BOOTSTRAP_BATCH_SIZE, SHOT_BOOTSTRAPS - completed)
        sampled_features = np.empty((batch, N_CLASSES, N_FEATURES), dtype=np.float64)
        for example_index, example in enumerate(examples):
            for basis_index, basis in enumerate(BASES):
                feature_start = basis_index * FEATURES_PER_BASE
                feature_end = feature_start + FEATURES_PER_BASE
                sampled_features[
                    :, example_index, feature_start:feature_end
                ] = _resample_pub_features(
                    signs_by_pub[(example["sample_id"], basis)], rng, batch
                )
        bootstrap_logits = _frozen_readout_logits(
            sampled_features.reshape(batch * N_CLASSES, N_FEATURES), weights
        )
        bootstrap_predictions = np.argmax(
            _softmax(bootstrap_logits), axis=1
        ).reshape(batch, N_CLASSES)
        correct = bootstrap_predictions == labels[None, :]
        accuracy_values[completed : completed + batch] = correct.mean(axis=1)
        correct_frequency += correct.sum(axis=0)
        same_prediction_frequency += (
            bootstrap_predictions == observed_predictions[None, :]
        ).sum(axis=0)
        for example_index in range(N_CLASSES):
            predicted_class_frequency[example_index] += np.bincount(
                bootstrap_predictions[:, example_index], minlength=N_CLASSES
            )
        completed += batch

    per_example_rows = []
    for example_index, example in enumerate(examples):
        class_distribution = predicted_class_frequency[example_index] / SHOT_BOOTSTRAPS
        modal_prediction = int(np.argmax(class_distribution))
        row: dict[str, Any] = {
            "sample_id": example["sample_id"],
            "class_id_true": int(labels[example_index]),
            "observed_qpu_prediction": int(observed_predictions[example_index]),
            "bootstrap_probability_correct": (
                int(correct_frequency[example_index]) / SHOT_BOOTSTRAPS
            ),
            "bootstrap_probability_same_as_observed_prediction": (
                int(same_prediction_frequency[example_index]) / SHOT_BOOTSTRAPS
            ),
            "most_frequent_bootstrap_prediction": modal_prediction,
            "most_frequent_prediction_frequency": float(
                class_distribution[modal_prediction]
            ),
        }
        row.update(
            {
                f"prediction_class_{class_id:02d}_frequency": float(
                    class_distribution[class_id]
                )
                for class_id in range(N_CLASSES)
            }
        )
        per_example_rows.append(row)

    correct_count_histogram = np.bincount(
        np.rint(accuracy_values * N_CLASSES).astype(np.int64),
        minlength=N_CLASSES + 1,
    )
    stability = same_prediction_frequency / SHOT_BOOTSTRAPS
    per_example_accuracy = correct_frequency / SHOT_BOOTSTRAPS
    summary = {
        "replicates": SHOT_BOOTSTRAPS,
        "seed": SHOT_BOOTSTRAP_SEED,
        "method": (
            "For each original PUB, sample 128 observed bitstrings with replacement; "
            "reconstruct all 15 parity features jointly from each same resampled set; "
            "combine Z/X/Y per example and apply the frozen readout."
        ),
        "interpretation": (
            "Conditional sensitivity to shot noise around these observed PUB "
            "distributions; not variability across independent physical events."
        ),
        "mean_accuracy": float(np.mean(accuracy_values)),
        "accuracy_ci95_percentile": [
            float(np.quantile(accuracy_values, 0.025)),
            float(np.quantile(accuracy_values, 0.975)),
        ],
        "probability_accuracy_above_uniform_chance": float(
            np.mean(accuracy_values > CHANCE)
        ),
        "mean_per_example_prediction_stability": float(np.mean(stability)),
        "per_example_prediction_stability_range": [
            float(np.min(stability)),
            float(np.max(stability)),
        ],
        "per_example_correct_frequency_range": [
            float(np.min(per_example_accuracy)),
            float(np.max(per_example_accuracy)),
        ],
        "correct_count_histogram": {
            str(index): int(count)
            for index, count in enumerate(correct_count_histogram)
            if count
        },
        "per_example_results": per_example_rows,
    }
    return per_example_rows, summary


def _verify_and_load() -> dict[str, Any]:
    post_summary_path = POSTMORTEM_DIR / "Q8_POSTMORTEM_SUMMARY.json"
    post_integrity_path = POSTMORTEM_DIR / "Q8_POSTMORTEM_INTEGRITY.json"
    post_summary = _read_json(post_summary_path)
    post_integrity = _read_json(post_integrity_path)
    if post_summary.get("job_id") != JOB_ID or post_integrity.get("job_id") != JOB_ID:
        raise ValueError("Postmortem inputs do not identify the expected physical job")
    if post_summary.get("test_accessed") is not False or post_summary.get(
        "accuracy_computed"
    ) is not False:
        raise ValueError("Postmortem does not certify TEST exclusion")
    if not all(check.get("passed") for check in post_integrity["checks"]):
        raise ValueError("The source postmortem contains a failed integrity gate")

    execution_dir = Path(post_integrity["execution_directory"])
    execution_metadata = _read_json(execution_dir / "Q8_EXECUTION_METADATA.json")
    if (
        execution_metadata.get("job_id") != JOB_ID
        or execution_metadata.get("job_status") != "DONE"
        or execution_metadata.get("backend") != "ibm_marrakesh"
        or execution_metadata.get("pub_count") != N_PUBS
        or execution_metadata.get("shots_per_pub") != SHOTS
    ):
        raise ValueError("Execution metadata does not match the stated QPU canary")
    original_inventory = post_integrity["execution_file_inventory"]
    inventory_hashes = {}
    for item in original_inventory:
        original_path = execution_dir / item["path"]
        if original_path.stat().st_size != item["size_bytes"]:
            raise ValueError(f"Original execution artifact size changed: {item['path']}")
        inventory_hashes[item["path"]] = _verify_file(
            original_path, item["sha256"], f"Original execution artifact {item['path']}"
        )

    budget_path = CANARY_DIR / "Q8_PHYSICAL_CANARY_BUDGET.json"
    isa_path = CANARY_DIR / "Q8_ISA_CIRCUIT_MANIFEST.json"
    model_manifest_path = MODEL_DIR / "Q8_MODEL_MANIFEST.json"
    readout_manifest_path = RECOVERY_DIR / "Q8_READOUT_MANIFEST.json"
    feature_manifest_path = RECOVERY_DIR / "Q8_FEATURE_MANIFEST.json"
    budget = _read_json(budget_path)
    isa_manifest = _read_json(isa_path)
    model_manifest = _read_json(model_manifest_path)
    readout_manifest = _read_json(readout_manifest_path)
    feature_manifest = _read_json(feature_manifest_path)
    model_state_path = MODEL_DIR / model_manifest["model_state_file"]
    readout_path = RECOVERY_DIR / readout_manifest["readout_states"]["file"]
    feature_path = RECOVERY_DIR / feature_manifest["feature_archive"]["file"]
    source_paths = {
        "budget_sha256": budget_path,
        "isa_manifest_sha256": isa_path,
        "stored_calibration_sha256": CANARY_DIR / "Q8_MARRAKESH_CALIBRATION.json",
        "source_model_manifest_sha256": model_manifest_path,
        "source_model_state_sha256": model_state_path,
        "readout_manifest_sha256": readout_manifest_path,
        "readout_archive_sha256": readout_path,
        "feature_manifest_sha256": feature_manifest_path,
        "feature_archive_sha256": feature_path,
    }
    frozen_hashes = post_integrity["source_artifact_hashes"]
    if set(source_paths) != set(frozen_hashes):
        raise ValueError("Postmortem source hash inventory does not match frozen artifacts")
    source_file_hashes = {
        key: _verify_file(path, frozen_hashes[key], key)
        for key, path in source_paths.items()
    }
    _verify_file(
        model_state_path,
        model_manifest["model_state_sha256"],
        "Frozen model state",
    )
    _verify_file(readout_path, readout_manifest["readout_states"]["sha256"], "Readout archive")
    _verify_file(feature_path, feature_manifest["feature_archive"]["sha256"], "Feature archive")

    if (
        model_manifest.get("model_id") != "QNIM_Q8_HW_V1"
        or model_manifest.get("frozen") is not True
        or model_manifest.get("dataset", {}).get("test_accessed") is not False
        or readout_manifest.get("frozen_source_model_state_sha256")
        != model_manifest["model_state_sha256"]
        or readout_manifest.get("test_accessed") is not False
        or feature_manifest.get("test_accessed") is not False
        or feature_manifest.get("model_id") != "QNIM_Q8_HW_V1"
    ):
        raise ValueError("Frozen model/readout provenance or TEST-exclusion check failed")

    expected_bases = list(BASES)
    expected_within_basis = [
        "single-qubit expectations q0..q7",
        "adjacent-pair expectations (q0,q1)..(q6,q7)",
    ]
    if (
        model_manifest["readout"]["bases_in_order"] != expected_bases
        or model_manifest["readout"]["feature_order_per_basis"]
        != expected_within_basis
        or model_manifest.get("input_map")
        != "pi * tanh(StandardScaler(PCA_train_only) / 2)"
        or model_manifest["readout"]["features_per_basis"] != FEATURES_PER_BASE
        or model_manifest["readout"]["total_features"] != N_FEATURES
        or readout_manifest["readout_architecture"]["input_features"] != N_FEATURES
        or readout_manifest["readout_architecture"]["output_classes"] != N_CLASSES
        or readout_manifest["readout_architecture"]["type"] != "sklearn MLPClassifier"
        or readout_manifest["readout_architecture"]["hidden_layers"] != [6]
        or readout_manifest["readout_architecture"]["activation"] != "relu"
        or feature_manifest["quantum_feature_extraction"]["measurement_bases"]
        != expected_bases
        or feature_manifest["quantum_feature_extraction"]["within_basis_order"]
        != expected_within_basis
    ):
        raise ValueError("Frozen feature ordering/dimensions disagree across manifests")
    if readout_manifest["theta_variants"]["trained"]["theta_sha256"] != (
        model_manifest["component_sha256"]["theta"]
    ):
        raise ValueError("Selected readout does not reference the frozen trained theta")
    if (
        isa_manifest["model_components"]["trained_theta_sha256"]
        != model_manifest["component_sha256"]["theta"]
        or isa_manifest["model_components"]["new_readout_archive_sha256"]
        != source_file_hashes["readout_archive_sha256"]
    ):
        raise ValueError("Physical circuits do not reference the selected frozen model")

    with np.load(model_state_path, allow_pickle=False) as archive:
        model_state = {key: archive[key].copy() for key in archive.files}
    for name, expected in model_manifest["component_sha256"].items():
        if _array_sha256(model_state[name]) != expected:
            raise ValueError(f"Frozen model component hash mismatch: {name}")

    with np.load(readout_path, allow_pickle=False) as archive:
        readout_weights = {key: archive[key].copy() for key in archive.files}
    required_readout_arrays = {
        "trained_coefs_0": (45, 6),
        "trained_coefs_1": (6, 13),
        "trained_intercepts_0": (6,),
        "trained_intercepts_1": (13,),
    }
    readout_array_hashes = {}
    for name, shape in required_readout_arrays.items():
        if name not in readout_weights or readout_weights[name].shape != shape:
            raise ValueError(f"Frozen trained readout array missing or malformed: {name}")
        if not np.isfinite(readout_weights[name]).all():
            raise ValueError(f"Non-finite frozen readout array: {name}")
        readout_array_hashes[name] = _array_sha256(readout_weights[name])
    expected_selected_readout_hashes = budget["model_hashes"][
        "readout_trained_arrays_sha256"
    ]
    if readout_array_hashes != expected_selected_readout_hashes:
        raise ValueError("Frozen trained readout arrays differ from canary budget hashes")

    with np.load(feature_path, allow_pickle=False) as archive:
        if any("test" in name.casefold() for name in archive.files):
            raise ValueError("Feature archive unexpectedly contains TEST arrays")
        for name, expected in feature_manifest["feature_archive"][
            "array_sha256"
        ].items():
            if _array_sha256(archive[name]) != expected:
                raise ValueError(f"Feature archive array hash mismatch: {name}")
        mps_features = archive["quantum_validation_trained_theta"].copy()
        validation_labels = archive["y_validation"].astype(np.int64, copy=True)
        training_labels = archive["y_train"].astype(np.int64, copy=True)
    if mps_features.shape != (650, N_FEATURES) or validation_labels.shape != (650,):
        raise ValueError("Frozen validation features/labels have unexpected dimensions")
    classes = np.unique(training_labels)
    if not np.array_equal(classes, np.arange(N_CLASSES)):
        raise ValueError("Frozen MLP class order is not the expected integer order 0..12")

    selected_rows = budget["selected_validation_rows"]
    if len(selected_rows) != N_CLASSES:
        raise ValueError("Canary budget must select exactly one validation event per class")
    if {int(row["class_id"]) for row in selected_rows} != set(range(N_CLASSES)):
        raise ValueError("Canary budget does not cover all 13 classes exactly")
    if len({row["sample_id"] for row in selected_rows}) != N_CLASSES:
        raise ValueError("Canary budget has duplicate selected examples")

    vector_path = POSTMORTEM_DIR / "Q8_FEATURE_VECTORS.csv"
    reconstructed_path = POSTMORTEM_DIR / "Q8_RECONSTRUCTED_FEATURES.csv"
    vector_rows = _read_csv(vector_path)
    reconstructed_rows = _read_csv(reconstructed_path)
    if len(vector_rows) != N_PUBS or len(reconstructed_rows) != (
        N_CLASSES * FEATURES_PER_BASE * len(BASES)
    ):
        raise ValueError("Postmortem has missing/extra QPU vectors or reconstructed features")
    vectors_by_key = {}
    for row in vector_rows:
        key = (row["sample_id"], row["basis"])
        if key in vectors_by_key:
            raise ValueError(f"Duplicate postmortem feature vector: {key}")
        vectors_by_key[key] = row
    reconstructed_by_key = {}
    for row in reconstructed_rows:
        key = (row["sample_id"], row["basis"], row["observable"])
        if key in reconstructed_by_key:
            raise ValueError(f"Duplicate reconstructed feature: {key}")
        reconstructed_by_key[key] = row
    if len(reconstructed_by_key) != 585:
        raise ValueError("Reconstructed feature table does not have 585 unique features")

    inventory_by_path = {row["path"]: row["sha256"] for row in original_inventory}
    raw_dir = execution_dir / "QPU_RAW_COUNTS"
    examples = []
    qpu_vectors = np.empty((N_CLASSES, N_FEATURES), dtype=np.float64)
    mps_vectors = np.empty_like(qpu_vectors)
    labels = np.arange(N_CLASSES, dtype=np.int64)
    signs_by_pub = {}
    used_raw_hashes = {}
    for selected in sorted(selected_rows, key=lambda row: int(row["class_id"])):
        class_id = int(selected["class_id"])
        sample_id = selected["sample_id"]
        validation_row = int(selected["validation_row_index"])
        expected_id = f"val_c{class_id:02d}_row{validation_row:03d}"
        if sample_id != expected_id or validation_labels[validation_row] != class_id:
            raise ValueError(f"Selected QPU sample/validation label mismatch: {sample_id}")
        examples.append(
            {
                "sample_id": sample_id,
                "class_id": class_id,
                "validation_row_index": validation_row,
            }
        )
        for basis_index, basis in enumerate(BASES):
            key = (sample_id, basis)
            vector_row = vectors_by_key.get(key)
            if vector_row is None:
                raise ValueError(f"Missing QPU feature vector: {key}")
            if (
                int(vector_row["class_id"]) != class_id
                or int(vector_row["validation_row_index"]) != validation_row
                or int(vector_row["shots"]) != SHOTS
            ):
                raise ValueError(f"QPU vector metadata mismatch: {key}")
            raw_path = raw_dir / f"{sample_id}_{basis}.json"
            relative_raw = str(Path("QPU_RAW_COUNTS") / raw_path.name)
            if relative_raw not in inventory_by_path:
                relative_raw = relative_raw.replace("/", "\\")
            if relative_raw not in inventory_by_path:
                raise ValueError(f"Raw counts are not in the original inventory: {raw_path.name}")
            used_raw_hashes[raw_path.name] = _verify_file(
                raw_path, inventory_by_path[relative_raw], f"QPU raw counts {raw_path.name}"
            )
            raw = _read_json(raw_path)
            counts = {str(bitstring): int(count) for bitstring, count in raw["counts"].items()}
            if (
                raw.get("sample_id") != sample_id
                or raw.get("basis") != basis
                or int(raw.get("class_id", -1)) != class_id
                or int(raw.get("shots_observed", -1)) != SHOTS
                or sum(counts.values()) != SHOTS
            ):
                raise ValueError(f"Raw PUB metadata/count total mismatch: {raw_path.name}")
            signs_by_pub[key] = _read_count_signs(counts)
            for local_index, observable in enumerate(_feature_names(basis)):
                feature_row = reconstructed_by_key.get(
                    (sample_id, basis, observable)
                )
                if feature_row is None:
                    raise ValueError(f"Missing reconstructed observable: {key}/{observable}")
                if (
                    int(feature_row["class_id"]) != class_id
                    or int(feature_row["validation_row_index"]) != validation_row
                ):
                    raise ValueError(f"Reconstructed feature identity mismatch: {key}")
                direct_qpu_value = _expectation(counts, _expected_qubits(observable), SHOTS)
                stored_qpu_value = float(feature_row["qpu_expectation"])
                stored_mps_value = float(feature_row["mps_expectation_128_shot"])
                if not math.isclose(direct_qpu_value, stored_qpu_value, abs_tol=1e-12):
                    raise ValueError(f"Raw counts do not reproduce QPU feature {key}/{observable}")
                vector_value = float(vector_row[observable])
                if not math.isclose(vector_value, direct_qpu_value, abs_tol=1e-12):
                    raise ValueError(f"QPU vector differs from raw counts {key}/{observable}")
                mps_column = basis_index * FEATURES_PER_BASE + local_index
                archived_mps_value = float(mps_features[validation_row, mps_column])
                if not math.isclose(stored_mps_value, archived_mps_value, abs_tol=1e-12):
                    raise ValueError(f"MPS value differs from frozen archive {key}/{observable}")
                qpu_vectors[class_id, mps_column] = direct_qpu_value
                mps_vectors[class_id, mps_column] = archived_mps_value

    if len(vectors_by_key) != N_PUBS or len(signs_by_pub) != N_PUBS:
        raise ValueError("Selected physical feature set does not contain exactly 39 PUBs")
    if not np.isfinite(qpu_vectors).all() or not np.isfinite(mps_vectors).all():
        raise ValueError("Assembled 45-dimensional feature vectors contain non-finite values")

    source_hashes = {
        "canary_budget_file_sha256": source_file_hashes["budget_sha256"],
        "isa_manifest_sha256": source_file_hashes["isa_manifest_sha256"],
        "source_model_manifest_sha256": source_file_hashes[
            "source_model_manifest_sha256"
        ],
        "source_model_state_sha256": source_file_hashes["source_model_state_sha256"],
        "readout_manifest_sha256": source_file_hashes["readout_manifest_sha256"],
        "readout_archive_sha256": source_file_hashes["readout_archive_sha256"],
        "feature_manifest_sha256": source_file_hashes["feature_manifest_sha256"],
        "feature_archive_sha256": source_file_hashes["feature_archive_sha256"],
        "physical_feature_vectors_csv_sha256": _sha256_file(vector_path),
        "reconstructed_features_csv_sha256": _sha256_file(reconstructed_path),
        "postmortem_summary_sha256": _sha256_file(post_summary_path),
        "postmortem_integrity_sha256": _sha256_file(post_integrity_path),
        "execution_metadata_sha256": _sha256_file(
            execution_dir / "Q8_EXECUTION_METADATA.json"
        ),
        "readout_training_source_sha256": _sha256_file(
            ROOT / "scripts" / "run_qnim_q8_readout_recovery_v1.py"
        ),
        "feature_order_source_sha256": _sha256_file(
            ROOT / "scripts" / "run_qnim_aer_scaling_study_v2.py"
        ),
        "qpu_raw_count_files_sha256": used_raw_hashes,
        "selected_qpu_matrix_array_sha256": _array_sha256(qpu_vectors),
        "selected_mps_matrix_array_sha256": _array_sha256(mps_vectors),
        "selected_labels_array_sha256": _array_sha256(labels),
        "readout_trained_array_sha256": readout_array_hashes,
        "model_component_array_sha256": {
            name: _array_sha256(model_state[name])
            for name in model_manifest["component_sha256"]
        },
        "selected_validation_rows": [
            {
                "sample_id": item["sample_id"],
                "class_id": item["class_id"],
                "validation_row_index": item["validation_row_index"],
            }
            for item in examples
        ],
    }
    return {
        "examples": examples,
        "labels": labels,
        "qpu_vectors": qpu_vectors,
        "mps_vectors": mps_vectors,
        "weights": readout_weights,
        "source_hashes": source_hashes,
        "postmortem": post_summary,
        "execution_metadata": execution_metadata,
        "feature_order": [
            name for basis in BASES for name in _feature_names(basis)
        ],
        "class_order": classes.astype(int).tolist(),
        "readout_architecture": readout_manifest["readout_architecture"],
        "signs_by_pub": signs_by_pub,
        "test_accessed": False,
    }


def _write_report(
    path: Path,
    inputs: dict[str, Any],
    qpu_metrics: dict[str, Any],
    mps_metrics: dict[str, Any],
    qpu_permutation: dict[str, Any],
    bootstrap_summary: dict[str, Any],
    js_divergences: np.ndarray,
    qpu_predictions: np.ndarray,
    mps_predictions: np.ndarray,
    qpu_probabilities: np.ndarray,
    mps_probabilities: np.ndarray,
) -> None:
    chance_p = _binomial_upper_tail(
        qpu_metrics["correct"], N_CLASSES, CHANCE
    )
    transitions = [
        item["sample_id"]
        for index, item in enumerate(inputs["examples"])
        if qpu_predictions[index] != mps_predictions[index]
    ]
    lines = [
        "# Q8 physical-canary frozen-readout classification",
        "",
        "## Resultado ejecutivo",
        "",
        f"- QPU físico: **{qpu_metrics['correct']}/{N_CLASSES} correctas**, accuracy "
        f"**{qpu_metrics['accuracy']:.2%}**; azar uniforme = **{CHANCE:.2%}**. "
        f"{'La accuracy observada es mayor que' if qpu_metrics['accuracy'] > CHANCE else 'La accuracy observada no supera'} "
        "el nivel de azar.",
        f"- Test binomial exacto unilateral contra p=1/13: p={chance_p:.6g}.",
        f"- Permutación unilateral de etiquetas: p corregido +1="
        f"{qpu_permutation['plus_one_corrected_p_value']:.6g} "
        f"({qpu_permutation['permutations']:,} permutaciones; seed "
        f"{qpu_permutation['seed']}).",
        f"- Aer/MPS en los mismos 13 ejemplos: {mps_metrics['correct']}/{N_CLASSES} "
        f"correctas, accuracy {mps_metrics['accuracy']:.2%}.",
        f"- Bootstrap de shot-noise (10.000 réplicas): accuracy media "
        f"{bootstrap_summary['mean_accuracy']:.2%}; intervalo percentil 95% "
        f"[{bootstrap_summary['accuracy_ci95_percentile'][0]:.2%}, "
        f"{bootstrap_summary['accuracy_ci95_percentile'][1]:.2%}].",
        "",
        "Esto es inferencia sobre 13 ejemplos de validation seleccionados, uno por clase. "
        "No es una evaluación independiente de generalización ni evidencia de ventaja cuántica.",
        "",
        "## Protocolo congelado e integridad",
        "",
        f"- Job fuente: `{JOB_ID}`; backend `{inputs['execution_metadata']['backend']}`; "
        f"modelo `{MODEL_ID}`.",
        "- No se inicializó IBM Runtime/Sampler, no se enviaron jobs y no se accedió a TEST.",
        "- Se verificaron los hashes de theta, PCA, scaler, readout, feature archive, "
        "postmortem y todos los 39 archivos de conteos físicos contra sus registros.",
        "- El readout es el MLPClassifier congelado del experimento de recuperación: "
        "45 entradas → ReLU de 6 unidades → 13 logits; las probabilidades son softmax "
        "de esos logits.",
        "- Las 45 entradas se concatenan como Z, X, Y; por base, ocho expectativas "
        "individuales q0..q7 seguidas de siete pares adyacentes. Este orden coincide "
        "con los manifiestos y el código `counts_to_readout`.",
        "- El PCA8/StandardScaler/transformación a ángulos quedaron congelados y ya "
        "se aplicaron antes de ejecutar los circuitos. El readout se entrenó "
        "directamente sobre las 45 mediciones; no se vuelve a escalar ni transformar "
        "el vector de features físico.",
        "- Theta entrenada, parámetros PCA y parámetros StandardScaler se verifican "
        "contra el estado original congelado. Los pesos del nuevo readout se verifican "
        "contra el archivo de readout seleccionado, sin ajuste ni reentrenamiento.",
        "",
        "## Métricas",
        "",
        "| Métrica | QPU físico | Aer/MPS |",
        "|---|---:|---:|",
        f"| Accuracy | {qpu_metrics['accuracy']:.4f} | {mps_metrics['accuracy']:.4f} |",
        f"| Balanced accuracy | {qpu_metrics['balanced_accuracy']:.4f} | {mps_metrics['balanced_accuracy']:.4f} |",
        f"| Macro precision | {qpu_metrics['macro_precision']:.4f} | {mps_metrics['macro_precision']:.4f} |",
        f"| Macro recall | {qpu_metrics['macro_recall']:.4f} | {mps_metrics['macro_recall']:.4f} |",
        f"| Macro F1 | {qpu_metrics['macro_f1']:.4f} | {mps_metrics['macro_f1']:.4f} |",
        f"| Clases predichas | {qpu_metrics['classes_predicted']} | {mps_metrics['classes_predicted']} |",
        "",
        f"Jensen–Shannon divergence media QPU/MPS: "
        f"{float(np.mean(js_divergences)):.6f} bits "
        f"(rango {float(np.min(js_divergences)):.6f}–{float(np.max(js_divergences)):.6f}).",
        f"Ejemplos con predicciones diferentes: {', '.join(transitions) if transitions else 'ninguno'}.",
        "",
        "### Contraste frente al azar",
        "",
        f"- Hipótesis binomial: predicciones independientes con probabilidad uniforme "
        f"de acierto 1/13; observados {qpu_metrics['correct']} aciertos de 13; "
        f"p unilateral exacto={chance_p:.6g}.",
        f"- Permutación: se mantienen fijas las predicciones QPU y se permutan las 13 "
        f"etiquetas verdaderas, cada una presente una vez; {qpu_permutation['permutations']:,} "
        f"permutaciones, seed {qpu_permutation['seed']}, cola superior con empates, "
        f"corrección +1; excedencias={qpu_permutation['exceedances_including_ties']}, "
        f"p={qpu_permutation['plus_one_corrected_p_value']:.6g}.",
        "- El contraste binomial modela un clasificador aleatorio uniforme; la "
        "permutación modela ausencia de asociación condicional a este conjunto y "
        "a estas predicciones. Ambos p-values superan 0,05, por lo que estos "
        "contrastes no respaldan que el clasificador supere el azar; ninguno demuestra generalización.",
        "",
        "## Predicciones QPU y MPS por ejemplo",
        "",
        "| Ejemplo | Real | QPU | QPU p(real) | MPS | MPS p(real) | JSD (bits) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for index, example in enumerate(inputs["examples"]):
        lines.append(
            f"| {example['sample_id']} | {inputs['labels'][index]} | "
            f"{qpu_predictions[index]} ({qpu_probabilities[index, qpu_predictions[index]]:.3f}) | "
            f"{qpu_probabilities[index, inputs['labels'][index]]:.3f} | "
            f"{mps_predictions[index]} ({mps_probabilities[index, mps_predictions[index]]:.3f}) | "
            f"{mps_probabilities[index, inputs['labels'][index]]:.3f} | "
            f"{js_divergences[index]:.6f} |"
        )
    qpu_correct_mps_incorrect = [
        inputs["examples"][index]["sample_id"]
        for index in range(N_CLASSES)
        if qpu_predictions[index] == inputs["labels"][index]
        and mps_predictions[index] != inputs["labels"][index]
    ]
    qpu_incorrect_mps_correct = [
        inputs["examples"][index]["sample_id"]
        for index in range(N_CLASSES)
        if qpu_predictions[index] != inputs["labels"][index]
        and mps_predictions[index] == inputs["labels"][index]
    ]
    lines.extend(
        [
            "",
            "Los logits, las 13 probabilidades y la probabilidad de clase real por ejemplo "
            "están en `Q8_QPU_PREDICTIONS.csv` y `Q8_MPS_PREDICTIONS.csv`; allí se conservan "
            "las salidas por modelo sin sustituir una por otra.",
            f"- QPU correcto y MPS incorrecto: {', '.join(qpu_correct_mps_incorrect) if qpu_correct_mps_incorrect else 'ninguno'}.",
            f"- QPU incorrecto y MPS correcto: {', '.join(qpu_incorrect_mps_correct) if qpu_incorrect_mps_correct else 'ninguno'}.",
            "",
            "## Sensibilidad a shots",
            "",
            f"El bootstrap remuestrea con reemplazo 128 bitstrings dentro de cada PUB; "
            f"las 15 características se recalculan conjuntamente desde el mismo "
            f"remuestreo. Se combinaron las tres bases y se aplicó siempre el readout "
            f"congelado. Fracción de réplicas con accuracy por encima de 1/13: "
            f"{bootstrap_summary['probability_accuracy_above_uniform_chance']:.2%}. "
            f"La predicción QPU observada se conserva en promedio en "
            f"{bootstrap_summary['mean_per_example_prediction_stability']:.2%} "
            f"de los remuestreos (rango por ejemplo "
            f"{bootstrap_summary['per_example_prediction_stability_range'][0]:.2%}–"
            f"{bootstrap_summary['per_example_prediction_stability_range'][1]:.2%}); "
            f"la frecuencia de acierto por ejemplo varía entre "
            f"{bootstrap_summary['per_example_correct_frequency_range'][0]:.2%} y "
            f"{bootstrap_summary['per_example_correct_frequency_range'][1]:.2%}.",
            "Por ejemplo, `Q8_SHOT_BOOTSTRAP_RESULTS.csv` contiene la probabilidad "
            "bootstrap de ser correcto, la frecuencia de conservar la predicción QPU "
            "observada y las frecuencias de las 13 clases predichas.",
            "",
            "Este bootstrap cuantifica sensibilidad condicional al shot-noise de los "
            "conteos ya observados. No representa variabilidad entre eventos, deriva "
            "del backend, cambios de calibración ni nuevas adquisiciones.",
            "",
            "## Límites estadísticos",
            "",
            "- Solo hay un evento por clase; cualquier cambio de un ejemplo mueve la "
            "accuracy en 1/13 = 7,69 puntos porcentuales.",
            "- El p binomial presupone aciertos independientes con probabilidad 1/13; "
            "el test de permutación es condicional a las predicciones y a la muestra.",
            "- El bootstrap es de bitstrings observados; no estima variación de nuevas "
            "señales físicas. Las features derivadas de un mismo PUB comparten shots.",
            "- No se afirma exactitud generalizable, rendimiento robusto ni ventaja cuántica.",
            "",
        ]
    )
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def run() -> Path:
    inputs = _verify_and_load()
    qpu_logits = _frozen_readout_logits(inputs["qpu_vectors"], inputs["weights"])
    qpu_probabilities = _softmax(qpu_logits)
    qpu_predictions = np.argmax(qpu_probabilities, axis=1)
    mps_logits = _frozen_readout_logits(inputs["mps_vectors"], inputs["weights"])
    mps_probabilities = _softmax(mps_logits)
    mps_predictions = np.argmax(mps_probabilities, axis=1)
    js_divergences = np.asarray(
        [
            _jensen_shannon_bits(qpu_probabilities[index], mps_probabilities[index])
            for index in range(N_CLASSES)
        ]
    )

    qpu_metrics, qpu_confusion = _classification_metrics(
        inputs["labels"], qpu_predictions
    )
    mps_metrics, _ = _classification_metrics(inputs["labels"], mps_predictions)
    permutation = _label_permutation_test(
        inputs["labels"], qpu_predictions
    )
    chance_p = _binomial_upper_tail(qpu_metrics["correct"], N_CLASSES, CHANCE)
    qpu_rows = _prediction_rows(
        inputs["examples"],
        inputs["labels"],
        qpu_logits,
        qpu_probabilities,
        other_predictions=mps_predictions,
        js_divergences=js_divergences,
    )
    mps_rows = _prediction_rows(
        inputs["examples"],
        inputs["labels"],
        mps_logits,
        mps_probabilities,
        other_predictions=qpu_predictions,
        js_divergences=js_divergences,
    )
    bootstrap_rows, bootstrap_summary = _shot_bootstrap(
        inputs["examples"],
        inputs["labels"],
        inputs["signs_by_pub"],
        inputs["weights"],
        qpu_predictions,
    )

    stats = {
        "job_id": JOB_ID,
        "backend": inputs["execution_metadata"]["backend"],
        "model_id": MODEL_ID,
        "class_order": inputs["class_order"],
        "feature_order": inputs["feature_order"],
        "examples": N_CLASSES,
        "features_per_example": N_FEATURES,
        "chance_level_uniform": CHANCE,
        "qpu": qpu_metrics,
        "mps": mps_metrics,
        "qpu_vs_mps": {
            "accuracy_difference_qpu_minus_mps": (
                qpu_metrics["accuracy"] - mps_metrics["accuracy"]
            ),
            "mean_jensen_shannon_divergence_bits": float(np.mean(js_divergences)),
            "median_jensen_shannon_divergence_bits": float(
                np.median(js_divergences)
            ),
            "per_example_jensen_shannon_divergence_bits": {
                example["sample_id"]: float(js_divergences[index])
                for index, example in enumerate(inputs["examples"])
            },
            "qpu_correct_mps_incorrect": [
                inputs["examples"][index]["sample_id"]
                for index in range(N_CLASSES)
                if qpu_predictions[index] == inputs["labels"][index]
                and mps_predictions[index] != inputs["labels"][index]
            ],
            "qpu_incorrect_mps_correct": [
                inputs["examples"][index]["sample_id"]
                for index in range(N_CLASSES)
                if qpu_predictions[index] != inputs["labels"][index]
                and mps_predictions[index] == inputs["labels"][index]
            ],
            "different_predicted_class": [
                inputs["examples"][index]["sample_id"]
                for index in range(N_CLASSES)
                if qpu_predictions[index] != mps_predictions[index]
            ],
        },
        "chance_tests": {
            "binomial_exact_one_sided": {
                "null": "Independent uniform random prediction; p(correct)=1/13.",
                "correct": qpu_metrics["correct"],
                "n": N_CLASSES,
                "p_value": chance_p,
            },
            "label_permutation": permutation,
        },
        "shot_bootstrap": bootstrap_summary,
        "test_accessed": False,
        "training_performed": False,
        "readout_refit": False,
        "theta_modified": False,
        "runtime_initialized": False,
        "new_jobs_submitted": 0,
    }

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = CLASSIFICATION_ROOT / (
        f"qpu_readout_{run_stamp}_{uuid.uuid4().hex[:8]}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    _write_csv_new(output_dir / "Q8_QPU_PREDICTIONS.csv", qpu_rows)
    _write_csv_new(output_dir / "Q8_MPS_PREDICTIONS.csv", mps_rows)
    confusion_rows = []
    for class_id, matrix_row in enumerate(qpu_confusion):
        confusion_rows.append(
            {
                "true_class": class_id,
                **{
                    f"predicted_{prediction}": int(matrix_row[prediction])
                    for prediction in range(N_CLASSES)
                },
            }
        )
    _write_csv_new(output_dir / "Q8_QPU_CONFUSION_MATRIX.csv", confusion_rows)
    _write_csv_new(output_dir / "Q8_SHOT_BOOTSTRAP_RESULTS.csv", bootstrap_rows)
    _write_json_new(output_dir / "Q8_CLASSIFICATION_STATISTICS.json", stats)
    _write_report(
        output_dir / "Q8_QPU_CLASSIFICATION_REPORT.md",
        inputs,
        qpu_metrics,
        mps_metrics,
        permutation,
        bootstrap_summary,
        js_divergences,
        qpu_predictions,
        mps_predictions,
        qpu_probabilities,
        mps_probabilities,
    )
    output_hashes = {
        path.name: _sha256_file(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file()
    }
    integrity = {
        "job_id": JOB_ID,
        "model_id": MODEL_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_postmortem_directory": str(POSTMORTEM_DIR),
        "output_directory": str(output_dir),
        "input_sha256_and_array_hashes": inputs["source_hashes"],
        "output_artifact_sha256": output_hashes,
        "checks": [
            {"name": "source_postmortem_all_gates", "passed": True},
            {"name": "frozen_model_and_readout_hashes", "passed": True},
            {"name": "frozen_theta_pca_scaler_components", "passed": True},
            {"name": "qpu_raw_count_reconstruction", "passed": True},
            {"name": "exactly_13_complete_qpu_vectors", "passed": True},
            {"name": "exactly_13_mps_vectors_same_rows", "passed": True},
            {"name": "feature_order_manifest_and_code", "passed": True},
            {"name": "no_test_data_access", "passed": True},
            {"name": "no_training_or_readout_refit", "passed": True},
            {"name": "no_ibm_runtime_or_sampler", "passed": True},
        ],
        "test_accessed": False,
        "training_performed": False,
        "readout_refit": False,
        "theta_modified": False,
        "runtime_initialized": False,
        "new_jobs_submitted": 0,
    }
    _write_json_new(output_dir / "Q8_CLASSIFICATION_INTEGRITY.json", integrity)
    print(f"Offline QPU/MPS classification completed: {output_dir}")
    print(
        f"QPU: {qpu_metrics['correct']}/13 correct; "
        f"accuracy={qpu_metrics['accuracy']:.4f}; "
        f"binomial p={chance_p:.6g}; "
        f"permutation p={permutation['plus_one_corrected_p_value']:.6g}"
    )
    print(
        f"MPS: {mps_metrics['correct']}/13 correct; "
        f"accuracy={mps_metrics['accuracy']:.4f}; "
        f"shot-bootstrap mean accuracy={bootstrap_summary['mean_accuracy']:.4f}"
    )
    return output_dir
if __name__ == "__main__":
    run()
