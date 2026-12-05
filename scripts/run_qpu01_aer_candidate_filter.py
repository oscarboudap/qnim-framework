"""Run the frozen MB-RUN QPU-01 candidate filter on the declared 390 TRAIN rows."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from scipy.stats import binom, binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.infrastructure.mbrun.exact_features import exact_features, finite_shot_features
from src.infrastructure.mbrun.pilot_circuit import build_pilot_circuit
from src.infrastructure.mbrun.scaling_spec import MBRunSpec


QPU01 = ROOT / "results" / "hardware_research" / "mbrun" / "qpu01"
RUN = (
    ROOT
    / "results"
    / "hardware_research"
    / "mbrun"
    / "optimizer_pilots"
    / "20261124T212036Z_360d7f46"
)
DATA = ROOT / "results" / "scaling_study" / "qnim_q1_6_dataset_v2_pca64"
IBM_AUDIT = ROOT / "results" / "hardware_research" / "preflight" / "ibm_environment_audit.json"
OUTPUT = QPU01 / "aer_candidate_filter"
SEEDS = (42, 43, 44)
CLASS_IDS = np.arange(13, dtype=np.int64)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261125
SHOTS = 256
BATCH_SIZE = 32


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _rank_historical_chains(audit: dict[str, Any]) -> tuple[str, dict[int, dict[str, Any]]]:
    ranked: list[tuple[float, str, dict[int, dict[str, Any]]]] = []
    for backend in audit["backends"]:
        calibration = backend["calibration"]
        readout = {
            int(item["physical_qubit"]): float(item["readout_error"])
            for item in calibration["qubits"]
            if item.get("readout_error") is not None
        }
        gate_error = {
            tuple(int(q) for q in item["qubits"]): float(item["gate_error"])
            for item in calibration["two_qubit_gates"]
            if item.get("name") == "cz" and item.get("gate_error") is not None
        }
        best_by_size: dict[int, dict[str, Any]] = {}
        for n_qubits in (16, 24):
            candidates = backend["connected_linear_layout_candidates"][str(n_qubits)][
                "layouts"
            ]
            valid: list[dict[str, Any]] = []
            for layout in candidates:
                if len(layout) != n_qubits or any(q not in readout for q in layout):
                    continue
                edge_records = []
                for left, right in zip(layout, layout[1:]):
                    forward = gate_error.get((left, right))
                    reverse = gate_error.get((right, left))
                    if forward is None or reverse is None:
                        break
                    edge_records.append(
                        {
                            "physical_edge": [left, right],
                            "error_forward": forward,
                            "error_reverse": reverse,
                            "error_mean": (forward + reverse) / 2.0,
                        }
                    )
                if len(edge_records) != n_qubits - 1:
                    continue
                ro = [readout[q] for q in layout]
                cz = [item["error_mean"] for item in edge_records]
                if any(not 0.0 <= value < 1.0 for value in ro + cz):
                    continue
                score = (sum(ro) + 2.0 * sum(cz)) / (
                    n_qubits + 2.0 * (n_qubits - 1)
                )
                valid.append(
                    {
                        "score": score,
                        "layout": [int(q) for q in layout],
                        "readout_error_by_physical_qubit": [
                            {"physical_qubit": int(q), "error": readout[q]}
                            for q in layout
                        ],
                        "cz_error_by_physical_edge": edge_records,
                        "mean_readout_error": float(np.mean(ro)),
                        "mean_cz_error": float(np.mean(cz)),
                        "max_readout_error": float(np.max(ro)),
                        "max_cz_error": float(np.max(cz)),
                        "t1_t2": [
                            {
                                "physical_qubit": int(item["physical_qubit"]),
                                "t1_raw": item.get("t1_seconds"),
                                "t2_raw": item.get("t2_seconds"),
                                "units": "unverified; excluded from noise model and ranking",
                            }
                            for item in calibration["qubits"]
                            if int(item["physical_qubit"]) in layout
                        ],
                        "candidate_count": len(candidates),
                        "valid_candidate_count": 0,
                    }
                )
            if not valid:
                raise RuntimeError(
                    f"No archived connected chain for {backend['name']} Q{n_qubits}"
                )
            for item in valid:
                item["valid_candidate_count"] = len(valid)
            best_by_size[n_qubits] = min(valid, key=lambda item: item["score"])
        combined = (
            best_by_size[16]["score"] + best_by_size[24]["score"]
        ) / 2.0
        ranked.append((combined, str(backend["name"]), best_by_size))
    if not ranked:
        raise RuntimeError("The archived audit contains no usable backend chains")
    _, backend_name, selected = min(ranked, key=lambda item: item[0])
    return backend_name, selected


def _noise_model(chain: dict[str, Any]) -> NoiseModel:
    model = NoiseModel()
    for logical_qubit, item in enumerate(chain["readout_error_by_physical_qubit"]):
        error = float(item["error"])
        model.add_readout_error(
            ReadoutError([[1.0 - error, error], [error, 1.0 - error]]),
            [logical_qubit],
        )
    for logical_left, item in enumerate(chain["cz_error_by_physical_edge"]):
        error = float(item["error_mean"])
        model.add_quantum_error(
            depolarizing_error(error, 2),
            "cz",
            [logical_left, logical_left + 1],
        )
    return model


def _finite_features(
    backend: AerSimulator,
    built: Any,
    inputs: np.ndarray,
    theta: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    output = np.empty((len(inputs), 3 * (2 * built.state_circuit.num_qubits - 1)))
    for start in range(0, len(inputs), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(inputs))
        output[start:stop] = finite_shot_features(
            backend,
            built,
            inputs[start:stop],
            theta,
            shots=SHOTS,
            simulator_seed=seed + start * 3,
            batch_size=stop - start,
        )
    return output


def _bootstrap_indices(labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    per_class = [np.flatnonzero(labels == class_id) for class_id in CLASS_IDS]
    if any(len(rows) != 30 for rows in per_class):
        raise ValueError("The QPU-01 evaluation rows must contain exactly 30 per class")
    return np.concatenate(
        [
            rng.choice(rows, size=(BOOTSTRAP_RESAMPLES, len(rows)), replace=True)
            for rows in per_class
        ],
        axis=1,
    )


def _metric_summary(
    labels: np.ndarray, predictions: np.ndarray, bootstrap: np.ndarray
) -> dict[str, float]:
    correct = np.asarray(predictions == labels, dtype=np.float64)
    accuracy_samples = correct[bootstrap].mean(axis=1)
    per_class = len(labels) // len(CLASS_IDS)
    class_columns = [
        np.arange(class_index * per_class, (class_index + 1) * per_class)
        for class_index in range(len(CLASS_IDS))
    ]
    balanced_samples = np.mean(
        [correct[bootstrap[:, columns]].mean(axis=1) for columns in class_columns],
        axis=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "accuracy_ci_low": float(np.quantile(accuracy_samples, 0.025)),
        "accuracy_ci_high": float(np.quantile(accuracy_samples, 0.975)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "balanced_accuracy_ci_low": float(np.quantile(balanced_samples, 0.025)),
        "balanced_accuracy_ci_high": float(np.quantile(balanced_samples, 0.975)),
    }


def _paired_delta(
    labels: np.ndarray,
    q_prediction: np.ndarray,
    untrained_prediction: np.ndarray,
    rff_prediction: np.ndarray,
    bootstrap: np.ndarray,
) -> dict[str, Any]:
    q_correct = (q_prediction == labels).astype(np.float64)
    untrained_correct = (untrained_prediction == labels).astype(np.float64)
    rff_correct = (rff_prediction == labels).astype(np.float64)
    delta_samples = q_correct[bootstrap].mean(axis=1) - np.maximum(
        untrained_correct[bootstrap].mean(axis=1),
        rff_correct[bootstrap].mean(axis=1),
    )
    delta = float(
        accuracy_score(labels, q_prediction)
        - max(
            accuracy_score(labels, untrained_prediction),
            accuracy_score(labels, rff_prediction),
        )
    )
    return {
        "delta_accuracy": delta,
        "ci_low": float(np.quantile(delta_samples, 0.025)),
        "ci_high": float(np.quantile(delta_samples, 0.975)),
        "baseline_selected_by_accuracy": (
            "untrained_theta"
            if accuracy_score(labels, untrained_prediction)
            >= accuracy_score(labels, rff_prediction)
            else "RFF"
        ),
    }


def _canonical_probabilities(estimator: Any, values: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(estimator.predict_proba(values), dtype=np.float64)
    classes = np.asarray(estimator.classes_, dtype=np.int64)
    if not np.array_equal(classes, CLASS_IDS):
        raise ValueError("A saved probability head has unexpected class ordering")
    if probabilities.shape != (len(values), len(CLASS_IDS)):
        raise ValueError("A saved probability head returned an unexpected shape")
    return probabilities


def _encoded_inputs(
    checkpoint: dict[str, Any], raw_inputs: np.ndarray, n_qubits: int
) -> np.ndarray:
    pca_scores = checkpoint["pca"].transform(raw_inputs)
    scaled_scores = checkpoint["scaler"].transform(pca_scores)
    return np.pi * np.tanh(scaled_scores[:, :n_qubits] / 2.0)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    started = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    qpu_manifest = json.loads((QPU01 / "execution_manifest.json").read_text(encoding="utf-8"))
    sample_indices = np.asarray(
        qpu_manifest["proposed_evaluation_set"]["indices"], dtype=np.int64
    )
    if len(sample_indices) != 390 or len(np.unique(sample_indices)) != 390:
        raise ValueError("QPU-01 must contain exactly 390 unique evaluation rows")

    raw_path = DATA / "X_train_raw.npy"
    labels_path = DATA / "y_train.npy"
    raw_train = np.load(raw_path, mmap_mode="r")
    train_labels = np.load(labels_path, mmap_mode="r")
    labels = np.asarray(train_labels[sample_indices], dtype=np.int64)
    if raw_train.shape != (2600, 16384) or not np.array_equal(
        np.unique(labels), CLASS_IDS
    ):
        raise ValueError("Unexpected TRAIN-only dataset shape or labels")
    if _sha256_array(sample_indices) != qpu_manifest["proposed_evaluation_set"]["indices_sha256"]:
        raise ValueError("The evaluation indices do not match the QPU-01 manifest hash")
    if _sha256_array(labels) != qpu_manifest["proposed_evaluation_set"]["labels_sha256"]:
        raise ValueError("The evaluation labels do not match the QPU-01 manifest hash")

    bootstrap = _bootstrap_indices(labels)
    audit = json.loads(IBM_AUDIT.read_text(encoding="utf-8"))
    historical_backend = next(
        item for item in audit["backends"] if item["name"] == "ibm_kingston"
    )
    selected_backend_name, chains = _rank_historical_chains(audit)
    if selected_backend_name != "ibm_kingston":
        historical_backend = next(
            item for item in audit["backends"] if item["name"] == selected_backend_name
        )
    calibration = historical_backend["calibration"]
    ideal_backend = AerSimulator(method="matrix_product_state")
    noisy_backends = {
        n_qubits: AerSimulator(
            method="matrix_product_state",
            noise_model=_noise_model(chains[n_qubits]),
        )
        for n_qubits in (16, 24)
    }

    feature_arrays: dict[str, np.ndarray] = {}
    probability_arrays: dict[str, np.ndarray] = {}
    prediction_arrays: dict[str, np.ndarray] = {}
    svm_score_arrays: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    model_hashes: dict[str, Any] = {}
    rff_predictions: dict[int, np.ndarray] = {}
    svm_predictions: dict[int, np.ndarray] = {}

    for n_qubits, optimizer, control_seed in (
        (16, "adam", 44),
        (24, "lbfgs", 42),
    ):
        classical_artifact = (
            RUN / "classical" / f"q{n_qubits}_seed{control_seed}.joblib"
        )
        classical = joblib.load(classical_artifact)["models"]
        pca_components = np.asarray(classical["pca_scaler"].n_features_in_)
        if int(pca_components) != n_qubits:
            raise ValueError("Saved classical scaler has an unexpected input width")
        seed_checkpoint = joblib.load(
            RUN / "checkpoints" / f"q{n_qubits}_seed{control_seed}_{optimizer}.joblib"
        )
        classical_angles = _encoded_inputs(
            seed_checkpoint, raw_train[sample_indices], n_qubits
        )
        classical_inputs = classical["pca_scaler"].transform(classical_angles)
        feature_arrays[f"q{n_qubits}_classical_inputs"] = classical_inputs
        rff_features = classical["rff"].transform(classical_inputs)
        feature_arrays[f"q{n_qubits}_rff_features"] = rff_features
        rff_probs = _canonical_probabilities(classical["rff_head"], rff_features)
        rff_predictions[n_qubits] = CLASS_IDS[rff_probs.argmax(axis=1)]
        probability_arrays[f"q{n_qubits}_rff"] = rff_probs
        prediction_arrays[f"q{n_qubits}_rff"] = rff_predictions[n_qubits]
        metric_rows.append(
            {
                "model": f"Q{n_qubits} RFF",
                "scenario": "classical",
                **_metric_summary(labels, rff_predictions[n_qubits], bootstrap),
            }
        )

        svm = classical["rbf_svm"]
        svm_pred = np.asarray(svm.predict(classical_inputs), dtype=np.int64)
        svm_scores = np.asarray(svm.decision_function(classical_inputs), dtype=np.float64)
        svm_predictions[n_qubits] = svm_pred
        prediction_arrays[f"q{n_qubits}_svm"] = svm_pred
        svm_score_arrays[f"q{n_qubits}_svm_decision_scores"] = svm_scores
        metric_rows.append(
            {
                "model": f"Q{n_qubits} SVM RBF",
                "scenario": "classical",
                **_metric_summary(labels, svm_pred, bootstrap),
            }
        )

    baseline_predictions: dict[tuple[int, int, str], np.ndarray] = {}
    all_models: dict[tuple[int, int], dict[str, Any]] = {}

    for n_qubits, optimizer in ((16, "adam"), (24, "lbfgs")):
        for seed in SEEDS:
            checkpoint_path = (
                RUN / "checkpoints" / f"q{n_qubits}_seed{seed}_{optimizer}.joblib"
            )
            checkpoint = joblib.load(checkpoint_path)
            if checkpoint.get("test_accessed") is not False:
                raise RuntimeError(f"Checkpoint has unsafe TEST metadata: {checkpoint_path.name}")
            if checkpoint.get("qpu_jobs_submitted") is not False:
                raise RuntimeError(f"Checkpoint has unsafe QPU metadata: {checkpoint_path.name}")
            angles = _encoded_inputs(checkpoint, raw_train[sample_indices], n_qubits)
            if angles.shape != (390, n_qubits) or not np.isfinite(angles).all():
                raise ValueError("Invalid frozen preprocessing output")
            built = build_pilot_circuit(MBRunSpec(n_qubits=n_qubits, seed=seed))
            theta_trained = np.asarray(checkpoint["parameters"], dtype=np.float64)
            theta_initial = np.asarray(checkpoint["initial_parameters"], dtype=np.float64)
            if theta_trained.shape != (2 * n_qubits,) or theta_initial.shape != theta_trained.shape:
                raise ValueError("Unexpected frozen theta dimensions")
            if len(built.quantum_parameters) != len(theta_trained):
                raise ValueError("The circuit does not match the checkpoint parameter dimension")
            head = checkpoint["head"]
            head_hash = _sha256_json(head.to_dict())
            expected_head_hash = checkpoint["result_payload"]["head_sha256"]
            if head_hash != expected_head_hash:
                raise ValueError("Frozen quantum head hash mismatch")

            model_id = f"q{n_qubits}_seed{seed}_{optimizer}"
            model_hashes[model_id] = {
                "checkpoint_path": str(checkpoint_path.relative_to(ROOT)),
                "checkpoint_sha256": _sha256_file(checkpoint_path),
                "theta_trained_sha256": _sha256_array(theta_trained),
                "theta_initial_sha256": _sha256_array(theta_initial),
                "head_sha256": head_hash,
                "pca_projection_sha256": _sha256_json(
                    {
                        "components": _sha256_array(checkpoint["pca"].components_),
                        "mean": _sha256_array(checkpoint["pca"].mean_),
                    }
                ),
                "scaler_sha256": _sha256_json(
                    {
                        "mean": _sha256_array(checkpoint["scaler"].mean_),
                        "scale": _sha256_array(checkpoint["scaler"].scale_),
                    }
                ),
                "encoded_inputs_sha256": _sha256_array(angles),
                "feature_order": "X singles+neighbors, then Y singles+neighbors, then Z singles+neighbors; logical qubits 0..n-1",
                "endianness": "Qiskit counts bitstring is decoded from right to left; rightmost character is logical qubit 0",
            }
            if seed == (44 if n_qubits == 16 else 42):
                selected_key = "q16" if n_qubits == 16 else "q24"
                if head_hash != qpu_manifest["models"][selected_key]["head_sha256"]:
                    raise ValueError("Selected candidate head differs from QPU-01 manifest")

            predictions_for_scenario: dict[str, dict[str, np.ndarray]] = {}
            for status, theta in (
                ("trained", theta_trained),
                ("untrained_theta", theta_initial),
            ):
                for scenario in ("ideal_exact", "ideal_256_shots", "historical_noise_256_shots"):
                    scenario_key = f"{model_id}_{status}_{scenario}"
                    if scenario == "ideal_exact":
                        features = exact_features(
                            ideal_backend, built, angles, theta, batch_size=BATCH_SIZE
                        )
                    else:
                        backend = (
                            ideal_backend
                            if scenario == "ideal_256_shots"
                            else noisy_backends[n_qubits]
                        )
                        sim_seed = (
                            20261125
                            + n_qubits * 100_000
                            + seed * 1_000
                            + (0 if status == "trained" else 10_000)
                            + (0 if scenario == "ideal_256_shots" else 50_000)
                        )
                        features = _finite_features(
                            backend,
                            built,
                            angles,
                            theta,
                            seed=sim_seed,
                        )
                    if features.shape != (390, 6 * n_qubits - 3):
                        raise RuntimeError(f"Unexpected feature shape for {scenario_key}")
                    probabilities = _canonical_probabilities(head.classifier, head.scaler.transform(features))
                    predictions = CLASS_IDS[probabilities.argmax(axis=1)]
                    feature_arrays[scenario_key] = features
                    probability_arrays[scenario_key] = probabilities
                    prediction_arrays[scenario_key] = predictions
                    predictions_for_scenario.setdefault(scenario, {})[status] = predictions
                    all_models.setdefault((n_qubits, seed), {})[
                        f"{status}_{scenario}"
                    ] = predictions
                    metric_rows.append(
                        {
                            "model": model_id,
                            "status": status,
                            "scenario": scenario,
                            **_metric_summary(labels, predictions, bootstrap),
                        }
                    )
                    print(f"completed {scenario_key}", flush=True)

            for scenario in ("ideal_exact", "ideal_256_shots", "historical_noise_256_shots"):
                delta = _paired_delta(
                    labels,
                    predictions_for_scenario[scenario]["trained"],
                    predictions_for_scenario[scenario]["untrained_theta"],
                    rff_predictions[n_qubits],
                    bootstrap,
                )
                metric_rows.append(
                    {
                        "model": model_id,
                        "status": "trained_minus_best_control",
                        "scenario": scenario,
                        **delta,
                    }
                )

    mcnemar_results: list[dict[str, Any]] = []
    for scenario in ("ideal_exact", "ideal_256_shots", "historical_noise_256_shots"):
        q16 = all_models[(16, 44)][f"trained_{scenario}"] == labels
        q24 = all_models[(24, 42)][f"trained_{scenario}"] == labels
        q16_only = int(np.sum(q16 & ~q24))
        q24_only = int(np.sum(~q16 & q24))
        discordant = q16_only + q24_only
        p_value = (
            float(binomtest(q16_only, discordant, p=0.5, alternative="two-sided").pvalue)
            if discordant
            else 1.0
        )
        mcnemar_results.append(
            {
                "scenario": scenario,
                "q16_only_correct": q16_only,
                "q24_only_correct": q24_only,
                "discordant_total": discordant,
                "exact_two_sided_p": p_value,
            }
        )

    chance_probability = 1.0 / len(CLASS_IDS)
    chance_threshold = float(binom.ppf(0.99, len(labels), chance_probability) / len(labels))
    selected_rows = [
        row
        for row in metric_rows
        if row.get("status") == "trained_minus_best_control"
        and row["model"] in ("q16_seed44_adam", "q24_seed42_lbfgs")
    ]
    selected_metrics = {
        (row["model"], row["scenario"]): row for row in selected_rows
    }
    selected_predictions_256 = {
        "q16_seed44_adam": all_models[(16, 44)]["trained_ideal_256_shots"],
        "q24_seed42_lbfgs": all_models[(24, 42)]["trained_ideal_256_shots"],
    }
    q256_accuracy = {
        model: float(accuracy_score(labels, prediction))
        for model, prediction in selected_predictions_256.items()
    }
    failure_reasons = []
    for model in ("q16_seed44_adam", "q24_seed42_lbfgs"):
        for scenario in ("ideal_exact", "ideal_256_shots", "historical_noise_256_shots"):
            row = selected_metrics[(model, scenario)]
            if row["delta_accuracy"] <= 0.02:
                failure_reasons.append(f"{model}/{scenario}: Delta_Q <= 2 percentage points")
            if row["ci_low"] <= 0.0 <= row["ci_high"]:
                failure_reasons.append(f"{model}/{scenario}: Delta_Q 95% CI includes zero")
        if q256_accuracy[model] <= chance_threshold:
            failure_reasons.append(
                f"{model}/ideal_256_shots: accuracy is not above the 99% chance threshold"
            )
    decision = "NO-GO FOR HARDWARE" if failure_reasons else "FILTER DID NOT TRIGGER NO-GO"

    np.savez_compressed(OUTPUT / "features_raw.npz", **feature_arrays)
    np.savez_compressed(OUTPUT / "probabilities.npz", **probability_arrays)
    np.savez_compressed(OUTPUT / "predictions.npz", **prediction_arrays)
    np.savez_compressed(OUTPUT / "svm_decision_scores.npz", **svm_score_arrays)
    run_manifest = {
        "protocol": "QPU-01 frozen Aer candidate filter; exploratory, not confirmatory",
        "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": time.perf_counter() - started,
        "test_accessed": False,
        "checkpoints_modified": False,
        "qpy_generated": False,
        "ibm_runtime_initialized": False,
        "jobs_submitted": False,
        "runtime_consumed": False,
        "data": {
            "source": "TRAIN only: X_train_raw.npy and y_train.npy",
            "source_raw_sha256": _sha256_file(raw_path),
            "source_labels_sha256": _sha256_file(labels_path),
            "sample_indices": sample_indices.tolist(),
            "sample_indices_sha256": _sha256_array(sample_indices),
            "labels_sha256": _sha256_array(labels),
            "labels_distribution": {
                str(int(class_id)): int(np.sum(labels == class_id))
                for class_id in CLASS_IDS
            },
            "event_ids_available": False,
        },
        "evaluation": {
            "qubits_and_optimizers": {"16": "Adam", "24": "L-BFGS"},
            "all_seeds_included": list(SEEDS),
            "selected_candidates": ["Q16 Adam seed 44", "Q24 L-BFGS seed 42"],
            "shots": SHOTS,
            "batch_size": BATCH_SIZE,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap": "paired, stratified by class; intervals conditional on one shot realization",
            "chance_probability": chance_probability,
            "chance_threshold_99_percent": chance_threshold,
            "feature_order": "basis-major X/Y/Z; within each basis singles q0..q(n-1), then adjacent pairs (0,1)..(n-2,n-1)",
            "endianness": "counts are decoded with rightmost bit as logical q0",
        },
        "historical_aer_noise": {
            "status": "ARCHIVED, INCOMPLETE SURROGATE; not current backend calibration",
            "audit_path": str(IBM_AUDIT.relative_to(ROOT)),
            "audit_sha256": _sha256_file(IBM_AUDIT),
            "backend": selected_backend_name,
            "calibration_timestamp": calibration["last_update_date"],
            "ranked_chains_by_qubit_count": chains,
            "noise_model": "per-edge two-qubit depolarizing channel from archived CZ gate_error; symmetric one-qubit readout bit-flip from archived readout_error",
            "excluded_noise": "T1/T2 excluded because archived units cannot be verified; one-qubit gate errors, durations, crosstalk, drift, and current backend properties unavailable",
        },
        "hashes": {
            "script_sha256": _sha256_file(Path(__file__)),
            "model_checkpoints": model_hashes,
            "features_raw_sha256": _sha256_file(OUTPUT / "features_raw.npz"),
            "probabilities_sha256": _sha256_file(OUTPUT / "probabilities.npz"),
            "predictions_sha256": _sha256_file(OUTPUT / "predictions.npz"),
            "svm_decision_scores_sha256": _sha256_file(OUTPUT / "svm_decision_scores.npz"),
        },
        "classical_controls": {
            "rff": "saved RBFSampler and logistic head; evaluation inputs use the same PCA, StandardScaler, tanh angle encoding, and control scaler as fitting; dimension 6n-3",
            "svm": "saved RBF SVC; evaluation inputs use the same PCA, StandardScaler, tanh angle encoding, and control scaler as fitting; raw decision scores saved",
            "head_comparability": "The exact same frozen logistic head is used for trained vs untrained theta. RFF uses its previously saved logistic head and SVM its previously saved SVC; these classifiers cannot share the quantum head while preserving their own feature spaces.",
        },
        "metrics": metric_rows,
        "mcnemar_selected_candidates": mcnemar_results,
        "selected_256_shot_accuracy": q256_accuracy,
        "decision": decision,
        "failure_reasons": failure_reasons,
    }
    _write_json(OUTPUT / "results.json", run_manifest)
    print(f"decision: {decision}", flush=True)


if __name__ == "__main__":
    main()
