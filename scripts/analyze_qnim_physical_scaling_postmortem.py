"""Analyze the completed Q8/Q12 jobs without submitting or retrieving jobs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_qnim_physical_scaling import (  # noqa: E402
    _load_dataset_and_models,
)
from run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    READOUT_BASES,
    _head_probabilities,
    _metrics,
    counts_to_readout,
)

PHYSICAL_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
    / "q8_q12_q16"
)
OUTPUT_NAMES = (
    "PHYSICAL_SCALING_FINAL_USAGE_RECONCILIATION.json",
    "PHYSICAL_SCALING_PREDICTIONS.csv",
    "PHYSICAL_SCALING_CONFUSION_MATRICES.csv",
    "PHYSICAL_SCALING_STATISTICS.json",
    "PHYSICAL_SCALING_PARTIAL_POSTMORTEM.md",
    "PHYSICAL_SCALING_INTEGRITY.json",
)
SEED = 42
BOOTSTRAP_REPLICATES = 10_000
PERMUTATION_REPLICATES = 100_000
SHOT_BOOTSTRAP_REPLICATES = 1_000
CLASS_IDS = np.arange(13)
MODEL_IDS = ("Q8_50", "Q12_50", "Q16_50")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _paired_stratified_bootstrap(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    class_delta = np.zeros(BOOTSTRAP_REPLICATES, dtype=np.float64)
    observed_delta = 0.0
    for class_id in CLASS_IDS:
        indices = np.flatnonzero(labels == class_id)
        delta = (
            (predictions_b[indices] == class_id).astype(np.float64)
            - (predictions_a[indices] == class_id).astype(np.float64)
        )
        observed_delta += float(delta.mean()) / len(CLASS_IDS)
        draws = rng.integers(
            0, len(indices), size=(BOOTSTRAP_REPLICATES, len(indices))
        )
        class_delta += delta[draws].mean(axis=1) / len(CLASS_IDS)
    return {
        "observed_delta_balanced_accuracy": observed_delta,
        "bootstrap_std": float(class_delta.std(ddof=1)),
        "ci_95_low": float(np.quantile(class_delta, 0.025)),
        "ci_95_high": float(np.quantile(class_delta, 0.975)),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": seed,
    }


def _paired_swap_permutation(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    correct_delta = (
        (predictions_b == labels).astype(np.int8)
        - (predictions_a == labels).astype(np.int8)
    )
    observed = float(
        np.mean(
            [
                correct_delta[labels == class_id].mean()
                for class_id in CLASS_IDS
            ]
        )
    )
    exceedances = 0
    completed = 0
    chunk_size = 1_000
    while completed < PERMUTATION_REPLICATES:
        size = min(chunk_size, PERMUTATION_REPLICATES - completed)
        signs = rng.integers(0, 2, size=(size, len(labels)), dtype=np.int8) * 2 - 1
        permuted = np.zeros(size, dtype=np.float64)
        for class_id in CLASS_IDS:
            mask = labels == class_id
            permuted += (
                signs[:, mask] @ correct_delta[mask]
            ) / (len(CLASS_IDS) * int(mask.sum()))
        exceedances += int(np.count_nonzero(np.abs(permuted) >= abs(observed)))
        completed += size
    return {
        "observed_delta_balanced_accuracy": observed,
        "p_value_two_sided": (exceedances + 1) / (PERMUTATION_REPLICATES + 1),
        "permutations": PERMUTATION_REPLICATES,
        "seed": seed,
        "null": "paired label swaps on per-example correctness, stratified balanced accuracy",
    }


def _holm_adjust(comparisons: list[dict[str, Any]]) -> None:
    ordered = sorted(
        range(len(comparisons)),
        key=lambda index: comparisons[index]["permutation"]["p_value_two_sided"],
    )
    adjusted_so_far = 0.0
    for rank, index in enumerate(ordered):
        raw = comparisons[index]["permutation"]["p_value_two_sided"]
        adjusted_so_far = max(
            adjusted_so_far, (len(ordered) - rank) * raw
        )
        comparisons[index]["permutation"]["holm_adjusted_p_value"] = min(
            1.0, adjusted_so_far
        )


def _single_pub_features(
    counts: dict[str, int],
    n_qubits: int,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    bitstrings = list(counts)
    shots = sum(int(value) for value in counts.values())
    if shots != 128:
        raise ValueError(f"Expected 128 shots in each PUB, got {shots}")
    probabilities = np.asarray([counts[key] / shots for key in bitstrings])
    vectors = []
    for bitstring in bitstrings:
        bits = bitstring[-n_qubits:].rjust(n_qubits, "0")
        values = np.asarray(
            [1.0 - 2.0 * int(bits[-(qubit + 1)]) for qubit in range(n_qubits)]
        )
        vectors.append(np.concatenate((values, values[:-1] * values[1:])))
    sampled_counts = rng.multinomial(shots, probabilities, size=replicates)
    return sampled_counts @ np.asarray(vectors, dtype=np.float64) / shots


def _shot_bootstrap(
    model_id: str,
    n_qubits: int,
    selected_rows: list[int],
    counts_by_row_basis: dict[tuple[int, str], dict[str, int]],
    state: dict[str, np.ndarray],
    labels: np.ndarray,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    rng = np.random.default_rng(seed)
    n_features = 6 * n_qubits - 3
    feature_samples = np.empty(
        (SHOT_BOOTSTRAP_REPLICATES, len(selected_rows), n_features),
        dtype=np.float64,
    )
    for example_index, row in enumerate(selected_rows):
        per_basis = [
            _single_pub_features(
                counts_by_row_basis[(row, basis)],
                n_qubits,
                SHOT_BOOTSTRAP_REPLICATES,
                rng,
            )
            for basis in READOUT_BASES
        ]
        feature_samples[:, example_index, :] = np.concatenate(per_basis, axis=1)

    probabilities = _head_probabilities(
        feature_samples.reshape(-1, n_features),
        tuple(state[key] for key in ("W1", "b1", "W2", "b2")),
    ).reshape(SHOT_BOOTSTRAP_REPLICATES, len(selected_rows), len(CLASS_IDS))
    predictions = probabilities.argmax(axis=2)
    correct = predictions == labels[None, :]
    per_class_accuracy = np.stack(
        [correct[:, labels == class_id].mean(axis=1) for class_id in CLASS_IDS],
        axis=1,
    )
    balanced_accuracy = per_class_accuracy.mean(axis=1)
    accuracy = correct.mean(axis=1)
    observed_features = np.asarray(
        [
            counts_to_readout(
                {basis: counts_by_row_basis[(row, basis)] for basis in READOUT_BASES},
                n_qubits,
            )
            for row in selected_rows
        ],
        dtype=np.float64,
    )
    observed_predictions = _head_probabilities(
        observed_features,
        tuple(state[key] for key in ("W1", "b1", "W2", "b2")),
    ).argmax(axis=1)
    return (
        {
            "replicates": SHOT_BOOTSTRAP_REPLICATES,
            "seed": seed,
            "resampling": (
                "resample 128 observed bitstrings with replacement independently "
                "within each PUB; derive all readout features jointly per bitstring"
            ),
            "balanced_accuracy_ci_95": [
                float(np.quantile(balanced_accuracy, 0.025)),
                float(np.quantile(balanced_accuracy, 0.975)),
            ],
            "accuracy_ci_95": [
                float(np.quantile(accuracy, 0.025)),
                float(np.quantile(accuracy, 0.975)),
            ],
            "mean_per_example_prediction_stability": float(
                np.mean(
                    [
                        (predictions[:, index] == observed_predictions[index]).mean()
                        for index in range(len(selected_rows))
                    ]
                )
            ),
            "mean_max_probability": float(probabilities.max(axis=2).mean()),
        },
        balanced_accuracy,
    )


def _load_raw_counts(
    run_dir: Path,
    model_id: str,
    selected_rows: list[int],
    n_qubits: int,
) -> tuple[dict[tuple[int, str], dict[str, int]], dict[str, Any]]:
    raw_path = run_dir / "raw_counts" / f"{model_id}_RAW_COUNTS.jsonl"
    job_record_path = run_dir / f"{model_id}_JOB_RECORD.json"
    job_record = json.loads(job_record_path.read_text(encoding="utf-8"))
    if job_record["model_id"] != model_id or job_record["final_status"] != "DONE":
        raise ValueError(f"{model_id} has no completed job record")
    if _sha256(raw_path) != job_record["raw_counts_sha256"]:
        raise ValueError(f"{model_id} raw counts hash mismatch")

    expected = {(row, basis) for row in selected_rows for basis in READOUT_BASES}
    result: dict[tuple[int, str], dict[str, int]] = {}
    with raw_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            key = (int(record["validation_row"]), record["basis"])
            if record["model_id"] != model_id or key not in expected or key in result:
                raise ValueError(f"{model_id} contains an unexpected/duplicate PUB")
            counts = {str(bitstring): int(value) for bitstring, value in record["counts"].items()}
            if (
                record["shots_observed"] != 128
                or sum(counts.values()) != 128
                or any(len(bits) != n_qubits for bits in counts)
            ):
                raise ValueError(f"{model_id} PUB count/bit width validation failed")
            result[key] = counts
    if set(result) != expected or len(result) != 780:
        raise ValueError(f"{model_id} did not provide all 780 expected PUBs")
    return result, {
        "path": str(raw_path.relative_to(ROOT)),
        "sha256": _sha256(raw_path),
        "pubs_verified": len(result),
        "shots_verified": sum(sum(row.values()) for row in result.values()),
        "job_record_sha256": _sha256(job_record_path),
        "job_id": job_record["job_id"],
        "metrics_usage_seconds": job_record["job_metrics_usage"]["quantum_seconds"],
        "reported_job_usage_seconds_at_collection": job_record["job_usage_seconds"],
    }


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def _balanced_accuracy_from_predictions(
    labels: np.ndarray, predictions: np.ndarray
) -> float:
    return float(
        np.mean(
            [
                (predictions[labels == class_id] == class_id).mean()
                for class_id in CLASS_IDS
            ]
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id:
        raise ValueError("--run-id must be a single directory name")
    run_dir = PHYSICAL_DIR / "executions" / args.run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    output_paths = [run_dir / name for name in OUTPUT_NAMES]
    if any(path.exists() for path in output_paths):
        raise FileExistsError("Postmortem outputs already exist; refusing to overwrite")

    manifest_path = PHYSICAL_DIR / "QNIM_PHYSICAL_SCALING_CIRCUIT_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    X_validation, y_validation, models, dataset_manifest, screening_integrity = (
        _load_dataset_and_models()
    )
    del X_validation
    selected_rows = manifest["validation_selection"]["rows"]
    labels = y_validation[selected_rows]
    if (
        len(selected_rows) != 260
        or selected_rows != sorted(set(selected_rows))
        or not np.array_equal(np.bincount(labels, minlength=13), np.full(13, 20))
    ):
        raise ValueError("Frozen validation selection is invalid")
    model_map = {model["model_id"]: model for model in models}
    manifest_models = {model["model_id"]: model for model in manifest["models"]}
    if set(model_map) != set(MODEL_IDS) or set(manifest_models) != set(MODEL_IDS):
        raise ValueError("Expected frozen Q8/Q12/Q16 models only")

    raw_data: dict[str, dict[tuple[int, str], dict[str, int]]] = {}
    raw_integrity: dict[str, Any] = {}
    qpy_integrity: dict[str, Any] = {}
    physical_probabilities: dict[str, np.ndarray] = {}
    aer_probabilities: dict[str, np.ndarray] = {}
    physical_predictions: dict[str, np.ndarray] = {}
    aer_predictions: dict[str, np.ndarray] = {}
    model_statistics: dict[str, Any] = {}
    prediction_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    shot_bootstrap_distributions: dict[str, np.ndarray] = {}

    for model_id in MODEL_IDS:
        model = model_map[model_id]
        model_manifest = manifest_models[model_id]
        pubs = model_manifest["pubs"]
        if len(pubs) != 780:
            raise ValueError(f"{model_id} manifest does not contain 780 PUBs")
        checked_qpy = 0
        for pub in pubs:
            qpy_path = PHYSICAL_DIR / pub["qpy_file"]
            if _sha256(qpy_path) != pub["qpy_sha256"]:
                raise ValueError(f"{model_id} QPY hash mismatch: {pub['qpy_file']}")
            checked_qpy += 1
        qpy_integrity[model_id] = {
            "qpy_files_verified": checked_qpy,
            "qpy_sha256_values_from_frozen_manifest": sorted(
                {pub["qpy_sha256"] for pub in pubs}
            ),
            "checkpoint_sha256": model["state_sha256"],
            "checkpoint_manifest_sha256": model["checkpoint_manifest_sha256"],
            "component_sha256": model["component_sha256"],
            "layout": model_manifest["physical_layout"],
        }

        model_aer_predictions = []
        model_aer_probabilities = []
        for row in selected_rows:
            prediction = model["predictions_lookup"][(model["checkpoint_id"], row)]
            model_aer_predictions.append(int(prediction["predicted_label"]))
            model_aer_probabilities.append(
                [
                    float(prediction[f"probability_class_{class_id:02d}"])
                    for class_id in CLASS_IDS
                ]
            )
        aer_pred = np.asarray(model_aer_predictions, dtype=np.int64)
        aer_prob = np.asarray(model_aer_probabilities, dtype=np.float64)
        aer_predictions[model_id] = aer_pred
        aer_probabilities[model_id] = aer_prob

        if model_id == "Q16_50":
            model_statistics[model_id] = {
                "physical_status": "UNAVAILABLE_JOB_ERROR_1319",
                "job_id": "dc4v845hdvas73bqe1i0",
                "physical_metrics": None,
                "aer_subset_metrics": _metrics(labels, aer_prob),
                "aer_full_validation_accuracy": model[
                    "aer_full_validation_accuracy"
                ],
                "aer_full_validation_balanced_accuracy": model[
                    "aer_full_validation_balanced_accuracy"
                ],
                "layout_from_prepared_manifest": model_manifest["physical_layout"],
                "reason": (
                    "Runtime job ended ERROR 1319; no verified result counts, so no "
                    "physical features or physical predictions are available."
                ),
            }
            raw_integrity[model_id] = {
                "status": "NO_VERIFIED_COUNTS",
                "expected_pubs": 780,
                "received_pubs": 0,
            }
            for index, row in enumerate(selected_rows):
                pred = int(aer_pred[index])
                record = {
                    "model_id": model_id,
                    "example_id": f"val_{row:04d}",
                    "validation_row": row,
                    "true_label": int(labels[index]),
                    "aer_predicted_label": pred,
                    "aer_correct": int(pred == labels[index]),
                    "aer_true_label_probability": float(
                        aer_prob[index, labels[index]]
                    ),
                    "physical_status": "UNAVAILABLE_JOB_ERROR_1319",
                    "physical_predicted_label": "",
                    "physical_correct": "",
                    "physical_true_label_probability": "",
                }
                record.update(
                    {
                        f"physical_probability_class_{class_id:02d}": ""
                        for class_id in CLASS_IDS
                    }
                )
                prediction_rows.append(record)
            continue

        counts, integrity = _load_raw_counts(
            run_dir, model_id, selected_rows, model["n_qubits"]
        )
        raw_data[model_id] = counts
        raw_integrity[model_id] = integrity
        features = np.asarray(
            [
                counts_to_readout(
                    {basis: counts[(row, basis)] for basis in READOUT_BASES},
                    model["n_qubits"],
                )
                for row in selected_rows
            ],
            dtype=np.float64,
        )
        if features.shape != (260, 6 * model["n_qubits"] - 3):
            raise ValueError(f"{model_id} reconstructed feature shape mismatch")
        physical_prob = _head_probabilities(
            features,
            tuple(model["state"][key] for key in ("W1", "b1", "W2", "b2")),
        )
        physical_pred = physical_prob.argmax(axis=1)
        physical_probabilities[model_id] = physical_prob
        physical_predictions[model_id] = physical_pred

        metric = _metrics(labels, physical_prob)
        precision, recall, _, _ = precision_recall_fscore_support(
            labels,
            physical_pred,
            labels=CLASS_IDS,
            zero_division=0,
        )
        metric["macro_precision"] = float(precision.mean())
        metric["macro_recall"] = float(recall.mean())
        metric["number_of_predicted_classes"] = int(np.unique(physical_pred).size)
        metric["probability_distribution"] = {
            "mean_max_probability": float(physical_prob.max(axis=1).mean()),
            "std_max_probability": float(physical_prob.max(axis=1).std(ddof=1)),
            "mean_true_class_probability": float(
                physical_prob[np.arange(len(labels)), labels].mean()
            ),
            "max_probability_quantiles": {
                str(q): float(np.quantile(physical_prob.max(axis=1), q))
                for q in (0.0, 0.25, 0.5, 0.75, 1.0)
            },
        }
        model_statistics[model_id] = {
            "physical_status": "RESULTS_AVAILABLE",
            "n_qubits": model["n_qubits"],
            "shots_per_pub": 128,
            "pubs": integrity["pubs_verified"],
            "physical_metrics": metric,
            "aer_subset_metrics": _metrics(labels, aer_prob),
            "aer_full_validation_accuracy": model[
                "aer_full_validation_accuracy"
            ],
            "aer_full_validation_balanced_accuracy": model[
                "aer_full_validation_balanced_accuracy"
            ],
            "layout": model_manifest["physical_layout"],
            "feature_count": int(features.shape[1]),
        }
        shot_summary, shot_deltas = _shot_bootstrap(
            model_id,
            model["n_qubits"],
            selected_rows,
            counts,
            model["state"],
            labels,
            SEED + model["n_qubits"],
        )
        model_statistics[model_id]["shot_uncertainty"] = shot_summary
        shot_bootstrap_distributions[model_id] = shot_deltas

        for class_id in CLASS_IDS:
            for predicted_class in CLASS_IDS:
                confusion_rows.append(
                    {
                        "model_id": model_id,
                        "true_class": int(class_id),
                        "predicted_class": int(predicted_class),
                        "count": int(metric["confusion_matrix"][class_id][predicted_class]),
                    }
                )
        for index, row in enumerate(selected_rows):
            record = {
                "model_id": model_id,
                "example_id": f"val_{row:04d}",
                "validation_row": row,
                "true_label": int(labels[index]),
                "aer_predicted_label": int(aer_pred[index]),
                "aer_correct": int(aer_pred[index] == labels[index]),
                "aer_true_label_probability": float(aer_prob[index, labels[index]]),
                "physical_status": "RESULTS_AVAILABLE",
                "physical_predicted_label": int(physical_pred[index]),
                "physical_correct": int(physical_pred[index] == labels[index]),
                "physical_true_label_probability": float(
                    physical_prob[index, labels[index]]
                ),
            }
            record.update(
                {
                    f"physical_probability_class_{class_id:02d}": float(
                        physical_prob[index, class_id]
                    )
                    for class_id in CLASS_IDS
                }
            )
            prediction_rows.append(record)

    comparisons: list[dict[str, Any]] = []
    comparison_pairs = [
        ("Q12_50_vs_Q8_50_physical", "Q8_50", "Q12_50", "physical"),
        ("Q8_50_physical_minus_Aer", "Q8_50", "Q8_50", "aer"),
        ("Q12_50_physical_minus_Aer", "Q12_50", "Q12_50", "aer"),
    ]
    for index, (name, model_a, model_b, mode) in enumerate(comparison_pairs):
        if mode == "physical":
            pred_a = physical_predictions[model_a]
            pred_b = physical_predictions[model_b]
        else:
            pred_a = aer_predictions[model_a]
            pred_b = physical_predictions[model_b]
        comparison = {
            "comparison": name,
            "metric": "balanced_accuracy",
            "model_a": model_a if mode == "physical" else f"{model_a}_Aer",
            "model_b": model_b if mode == "physical" else f"{model_b}_physical",
            "delta_b_minus_a": _balanced_accuracy_from_predictions(
                labels, pred_b
            )
            - _balanced_accuracy_from_predictions(labels, pred_a),
            "bootstrap": _paired_stratified_bootstrap(
                labels, pred_a, pred_b, SEED + index
            ),
            "permutation": _paired_swap_permutation(
                labels, pred_a, pred_b, SEED + 100 + index
            ),
        }
        comparison["delta_b_minus_a"] = comparison["bootstrap"][
            "observed_delta_balanced_accuracy"
        ]
        comparisons.append(comparison)
    _holm_adjust(comparisons)

    qpu_delta_shot = (
        shot_bootstrap_distributions["Q12_50"]
        - shot_bootstrap_distributions["Q8_50"]
    )
    shot_delta_summary = {
        "comparison": "Q12_50_minus_Q8_50_physical_balanced_accuracy",
        "replicates": SHOT_BOOTSTRAP_REPLICATES,
        "seed": SEED,
        "delta_mean": float(qpu_delta_shot.mean()),
        "delta_ci_95": [
            float(np.quantile(qpu_delta_shot, 0.025)),
            float(np.quantile(qpu_delta_shot, 0.975)),
        ],
        "interpretation": (
            "Finite-shot resampling uncertainty on the fixed 260 examples; not a "
            "sampling interval for population generalization."
        ),
    }

    reconciliation = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_run_id": args.run_id,
        "source_note": (
            "Read-only post-run usage reconciliation; original per-job records remain "
            "unchanged. job.usage() initially returned zero for Q8/Q12; final metrics "
            "and account-period deltas below are used."
        ),
        "backend": "ibm_marrakesh",
        "instance": "open-instance",
        "models": {
            "Q8_50": {
                "job_id": "dc4v75lhdvas73bqe010",
                "status": "DONE",
                "final_quantum_seconds": 30,
                "account_seconds_delta": 30,
                "account_ru_delta": 0.494377,
                "job_usage_ru_api": "unsupported_by_installed_runtime",
                "verified_pubs": 780,
                "verified_shots": 99840,
            },
            "Q12_50": {
                "job_id": "dc4v7l6q4uuc73a9hrgg",
                "status": "DONE",
                "final_quantum_seconds": 31,
                "account_seconds_delta": 31,
                "account_ru_delta": 0.503887,
                "job_usage_ru_api": "unsupported_by_installed_runtime",
                "verified_pubs": 780,
                "verified_shots": 99840,
            },
            "Q16_50": {
                "job_id": "dc4v845hdvas73bqe1i0",
                "status": "ERROR",
                "error_code": 1319,
                "error": "Job was out of sync and in an unexpected state.",
                "final_reported_quantum_seconds": 0,
                "account_seconds_delta": 0,
                "account_ru_delta": 0.0,
                "verified_pubs": 0,
                "verified_shots": 0,
                "qualification": (
                    "Zero usage was reported by final job/account metrics; this does "
                    "not establish that no physical execution occurred."
                ),
                "retry_performed": False,
            },
        },
        "campaign_totals_observed": {
            "completed_jobs": 2,
            "error_jobs": 1,
            "verified_pubs": 1560,
            "verified_shots": 199680,
            "account_seconds_delta": 61,
            "account_ru_delta": 0.998264,
            "remaining_seconds_after_reconciliation": 494,
            "remaining_ru_after_reconciliation": 8.355415,
        },
    }

    calibration_hashes = {}
    calibration_summary = {}
    for model_id in MODEL_IDS:
        path = run_dir / "calibration" / f"{model_id}_CALIBRATION.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        calibration_hashes[model_id] = _sha256(path)
        calibration_summary[model_id] = {
            "sha256": calibration_hashes[model_id],
            "captured_at_utc": data["captured_at_utc"],
            "backend": data["backend"],
            "layout": manifest_models[model_id]["physical_layout"],
        }
    reconciliation["calibration_snapshots"] = calibration_summary

    statistics = {
        "analysis_status": "PARTIAL_EXPLORATORY",
        "primary_metric": "balanced_accuracy",
        "seed": SEED,
        "dataset_id": "QNIM_Q1_6_DATASET_V2_PCA64",
        "dataset_manifest_sha256": _sha256(
            ROOT
            / "results"
            / "scaling_study"
            / "qnim_q1_6_dataset_v2_pca64"
            / "dataset_manifest.json"
        ),
        "validation_examples": 260,
        "examples_per_class": 20,
        "test_accessed": False,
        "models": model_statistics,
        "comparisons": comparisons,
        "shot_uncertainty_comparison": shot_delta_summary,
        "statistical_caveat": (
            "Validation data were used in previous exploratory work. P-values are "
            "exploratory, not independent confirmation; Q16 has no verified physical "
            "predictions and the three-model trend cannot be tested."
        ),
        "software": {
            "python": platform.python_version(),
            "numpy": _version("numpy"),
            "scikit_learn": _version("scikit-learn"),
            "qiskit": _version("qiskit"),
            "qiskit_ibm_runtime": _version("qiskit-ibm-runtime"),
        },
    }

    lines = [
        "# QNIM Physical Scaling — postmortem parcial",
        "",
        f"- Ejecución: `{args.run_id}`",
        "- Backend: IBM Marrakesh; instancia `open-instance`.",
        "- Estado: **parcial y exploratorio**. Solo Q8-50 y Q12-50 tienen conteos físicos verificados.",
        "- Datos: V2 VALIDATION, 260 ejemplos estratificados (20 por clase). TEST no fue accedido.",
        "- Readouts, checkpoints, selección, circuitos y layouts permanecieron congelados.",
        "",
        "## Resultados físicos verificados",
        "",
        "| Modelo | Estado | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Clases predichas | PUBs verificados |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in ("Q8_50", "Q12_50"):
        entry = model_statistics[model_id]
        metric = entry["physical_metrics"]
        lines.append(
            f"| {model_id.replace('_', '-')} | disponible | "
            f"{_percent(metric['accuracy'])} | {_percent(metric['balanced_accuracy'])} | "
            f"{_percent(metric['macro_precision'])} | {_percent(metric['macro_recall'])} | "
            f"{_percent(metric['macro_f1'])} | "
            f"{metric['number_of_predicted_classes']}/13 | {entry['pubs']} |"
        )
    lines.extend(
        [
            "| Q16-50 | ERROR 1319; sin conteos verificables | — | — | — | — | — | — | 0 |",
            "",
            f"Aer/MPS, mismos 260 ejemplos: Q8-50 balanced accuracy "
            f"{_percent(model_statistics['Q8_50']['aer_subset_metrics']['balanced_accuracy'])}; "
            f"Q12-50 {_percent(model_statistics['Q12_50']['aer_subset_metrics']['balanced_accuracy'])}; "
            f"Q16-50 {_percent(model_statistics['Q16_50']['aer_subset_metrics']['balanced_accuracy'])}.",
            "",
            "## Calibración y layouts congelados",
            "",
        ]
    )
    for model_id in MODEL_IDS:
        calibration = calibration_summary[model_id]
        layout_text = ", ".join(str(qubit) for qubit in calibration["layout"])
        lines.append(
            f"- {model_id.replace('_', '-')}: layout físico [{layout_text}]; "
            f"snapshot `{calibration['sha256']}` capturado "
            f"{calibration['captured_at_utc']}; Target actualizado "
            f"{calibration['backend']['calibration_last_update']}."
        )
    lines.extend(
        [
            "",
            "## Comparaciones",
            "",
        ]
    )
    for comparison in comparisons:
        bootstrap = comparison["bootstrap"]
        permutation = comparison["permutation"]
        lines.append(
            f"- **{comparison['comparison']}**: Δ balanced accuracy "
            f"{_percent(comparison['delta_b_minus_a'])}; bootstrap 95% CI "
            f"[{_percent(bootstrap['ci_95_low'])}, {_percent(bootstrap['ci_95_high'])}], "
            f"SD={_percent(bootstrap['bootstrap_std'])}; paired permutation "
            f"p={permutation['p_value_two_sided']:.5f}, "
            f"Holm p={permutation['holm_adjusted_p_value']:.5f}."
        )
    lines.extend(
        [
            "",
            f"- Incertidumbre de shots Q12−Q8 (bootstrap conjunto de bitstrings por PUB, "
            f"{SHOT_BOOTSTRAP_REPLICATES} réplicas): ΔBA media "
            f"{_percent(shot_delta_summary['delta_mean'])}; 95% CI "
            f"[{_percent(shot_delta_summary['delta_ci_95'][0])}, "
            f"{_percent(shot_delta_summary['delta_ci_95'][1])}].",
            "- Las permutaciones son exploratorias; no son confirmación independiente.",
            "",
            "## Consumo y fallo Q16",
            "",
            "- Q8-50: DONE; 30 s; Δ de cuenta 0.494377 RU; 780 PUBs y 99.840 shots verificados.",
            "- Q12-50: DONE; 31 s; Δ de cuenta 0.503887 RU; 780 PUBs y 99.840 shots verificados.",
            "- Q16-50: ERROR 1319, “Job was out of sync and in an unexpected state.” No se reintentó; no se generaron predicciones ni matriz física Q16.",
            "- Consumo reconciliado Q8+Q12: 61 s y 0.998264 RU. Q16 tuvo métricas finales/reportes de cuota en cero; esto no prueba que no hubiera ejecución física.",
            "- Los registros originales Q8/Q12, que capturaron `job.usage()=0` al recoger resultados, se conservaron; la reconciliación final está en `PHYSICAL_SCALING_FINAL_USAGE_RECONCILIATION.json`.",
            "",
            "## Interpretación y límites",
            "",
            "- La comparación física disponible es Q8 frente a Q12; Q16 no es evaluable. No se puede afirmar una tendencia Q8→Q12→Q16 ni concluir si aumentar qubits mejora sistemáticamente.",
            "- La diferencia Q12−Q8 y su incertidumbre se presentan como evidencia exploratoria sobre esta selección fija. VALIDATION fue usada en exploraciones previas; no representa generalización independiente.",
            "- Las métricas de shot-bootstrap condicionan en estos 260 ejemplos y en la distribución empírica de bitstrings observada. No cuantifican variación entre calibraciones ni entre días.",
            "- El diseño no permite atribuir causalidad exclusivamente al número de qubits: cambian dimensiones de readout y checkpoints entre arquitecturas.",
            "",
            "## Artefactos",
            "",
            "- `PHYSICAL_SCALING_PREDICTIONS.csv`: predicciones Aer/MPS y físicas por ejemplo; celdas físicas Q16 vacías con estado explícito.",
            "- `PHYSICAL_SCALING_CONFUSION_MATRICES.csv`: matrices Q8/Q12 solamente.",
            "- `PHYSICAL_SCALING_STATISTICS.json`: métricas, bootstrap, permutaciones y shot uncertainty.",
            "- Los conteos crudos y snapshots originales permanecen en `raw_counts/` y `calibration/`.",
            "",
        ]
    )
    report_text = "\n".join(lines)

    _write_json(run_dir / OUTPUT_NAMES[0], reconciliation)
    prediction_columns = list(prediction_rows[0])
    with (run_dir / OUTPUT_NAMES[1]).open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=prediction_columns)
        writer.writeheader()
        writer.writerows(prediction_rows)
    with (run_dir / OUTPUT_NAMES[2]).open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("model_id", "true_class", "predicted_class", "count"),
        )
        writer.writeheader()
        writer.writerows(confusion_rows)
    _write_json(run_dir / OUTPUT_NAMES[3], statistics)
    with (run_dir / OUTPUT_NAMES[4]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(report_text)

    input_hashes = {
        "circuit_manifest_sha256": _sha256(manifest_path),
        "preflight_integrity_sha256": _sha256(
            PHYSICAL_DIR / "QNIM_PHYSICAL_SCALING_INTEGRITY.json"
        ),
        "dataset_manifest_sha256": statistics["dataset_manifest_sha256"],
        "raw_counts": raw_integrity,
        "qpy_and_model_components": qpy_integrity,
        "calibration_snapshots": calibration_hashes,
    }
    output_hashes = {
        name: _sha256(run_dir / name) for name in OUTPUT_NAMES[:-1]
    }
    integrity = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "analysis_script_sha256": _sha256(Path(__file__)),
        "input_hashes_and_checks": input_hashes,
        "generated_artifact_sha256": output_hashes,
        "campaign_ledger_sha256": _sha256(run_dir / "SUBMISSION_LEDGER.jsonl"),
        "integrity_file_excludes_its_own_hash": True,
        "dataset_transformers_refitted": False,
        "test_accessed": False,
        "jobs_submitted_by_analysis": 0,
        "sampler_initialized_by_analysis": False,
        "q16_raw_counts_present": False,
        "dataset_manifest_status": dataset_manifest["status"],
        "screening_integrity_sha256": _sha256(
            PHYSICAL_DIR.parent.parent
            / "q8_scaling"
            / "fast_screening"
            / "QNIM_FAST_SCALING_INTEGRITY.json"
        ),
    }
    _write_json(run_dir / OUTPUT_NAMES[5], integrity)

    print(json.dumps({
        "report": str(run_dir / OUTPUT_NAMES[4]),
        "statistics": str(run_dir / OUTPUT_NAMES[3]),
        "outputs": list(OUTPUT_NAMES),
        "Q8_balanced_accuracy": model_statistics["Q8_50"]["physical_metrics"]["balanced_accuracy"],
        "Q12_balanced_accuracy": model_statistics["Q12_50"]["physical_metrics"]["balanced_accuracy"],
        "Q16_physical_status": model_statistics["Q16_50"]["physical_status"],
        "delta_Q12_minus_Q8": comparisons[0]["delta_b_minus_a"],
        "shot_bootstrap_delta_ci_95": shot_delta_summary["delta_ci_95"],
    }, indent=2))


if __name__ == "__main__":
    main()
