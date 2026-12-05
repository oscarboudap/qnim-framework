"""Train, compile, and preflight the Q8-to-Q16 integer sweep; never submit jobs."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_qnim_physical_scaling import (  # noqa: E402
    BACKEND_NAME,
    INSTANCE_NAME,
    SCREENING_DIR,
    _check_calibration,
    _calibration_maps,
    _check_job_limits,
    _compile_models,
    _connect_runtime,
    _current_target_snapshot,
    _load_dataset_and_models,
    _runtime_preflight,
)
from run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    READOUT_BASES,
    _metrics,
    build_measurement_circuits,
    load_train_only,
    mlp_parameter_count,
    readout_feature_count,
)
from run_qnim_fast_scaling_screen import (  # noqa: E402
    BATCH_SIZE,
    LEARNING_RATE,
    SEED,
    SHOTS,
    _fit_new_head,
    _predict,
    _prepare_inputs,
    _save_checkpoint,
    _train_theta,
)
from train_qnim_q8_hw_v1 import _array_sha256  # noqa: E402

CAMPAIGN_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
    / "q8_to_q16_integer_sweep"
)
PREVIOUS_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
    / "q8_q12_q16"
)
PREVIOUS_RUN = PREVIOUS_DIR / "executions" / "20261127T211805Z"
LAYOUT_PATH = (87, 97, 107, 108, 109, 118, 129, 128, 127, 137, 147, 146, 145, 144, 143, 142)
MODEL_IDS = tuple(f"Q{n}_50" for n in range(8, 17))
NEW_MODEL_IDS = tuple(model for model in MODEL_IDS if model not in {"Q8_50", "Q12_50"})
LOCAL_TRAINED_MODEL_IDS = tuple(
    model for model in MODEL_IDS if model not in {"Q8_50", "Q12_50", "Q16_50"}
)
PRIORITY_MODELS = ("Q10_50", "Q14_50", "Q16_50")
N_CLASSES = 13
N_EXAMPLES = 260
EXAMPLES_PER_CLASS = 20
PUBS_PER_MODEL = N_EXAMPLES * len(READOUT_BASES)
BOOTSTRAP_SELECTION_SEED = 20261127
TRANSPILE_SEED = 20261127


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _write_progress_csv(
    path: Path, rows: list[dict[str, Any]], fields: list[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _save_progress(
    model_dir: Path,
    log_path: Path,
    step: int,
    theta: np.ndarray,
    history: list[dict[str, Any]],
) -> None:
    _write_progress_csv(
        log_path,
        history,
        [
            "model_id",
            "step",
            "loss_plus",
            "loss_minus",
            "paired_loss",
            "update_norm",
            "theta_norm",
            "elapsed_seconds",
        ],
    )
    if step % 10 == 0:
        np.savez(model_dir / f"theta_step_{step:03d}.npz", theta=theta)


def _frozen_prediction_rows(
    model: dict[str, Any],
    labels: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for row in range(labels.size):
        source = model["predictions_lookup"][(model["checkpoint_id"], row)]
        if int(source["true_label"]) != int(labels[row]):
            raise ValueError(f"{model['model_id']} Aer label mismatch at row {row}")
        probabilities = [
            float(source[f"probability_class_{class_id:02d}"])
            for class_id in range(N_CLASSES)
        ]
        predicted = int(source["predicted_label"])
        rows.append(
            {
                "model_id": model["model_id"],
                "validation_row": row,
                "example_id": f"val_{row:04d}",
                "true_label": int(labels[row]),
                "predicted_label": predicted,
                "correct": int(predicted == labels[row]),
                "true_label_probability": probabilities[int(labels[row])],
                "prediction_confidence": max(probabilities),
                **{
                    f"probability_class_{class_id:02d}": probabilities[class_id]
                    for class_id in range(N_CLASSES)
                },
            }
        )
    probabilities = np.asarray(
        [
            [
                float(
                    model["predictions_lookup"][
                        (model["checkpoint_id"], row)
                    ][f"probability_class_{class_id:02d}"]
                )
                for class_id in range(N_CLASSES)
            ]
            for row in range(labels.size)
        ],
        dtype=np.float64,
    )
    return _metrics(labels, probabilities), rows


def _train_new_model(
    model_id: str,
    n_qubits: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    output_root: Path = CAMPAIGN_DIR,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], float]:
    started = time.perf_counter()
    backend, circuit_info = build_measurement_circuits(n_qubits)
    train_angles, validation_angles, transform_state, pca_seconds, explained_variance = (
        _prepare_inputs(n_qubits, X_train, X_validation)
    )
    head, head_seconds = _fit_new_head(
        backend, circuit_info, train_angles, y_train
    )
    model_dir = output_root / "checkpoints" / model_id
    model_dir.mkdir(parents=True, exist_ok=False)
    log_path = output_root / "training_logs" / f"{model_id}_TRAINING.csv"

    def persist(step: int, theta: np.ndarray, history: list[dict[str, Any]]) -> None:
        _save_progress(model_dir, log_path, step, theta, history)

    theta, history, spsa_seconds = _train_theta(
        model_id,
        backend,
        circuit_info,
        train_angles,
        y_train,
        head,
        steps=50,
        progress_callback=persist,
    )
    W1, b1, W2, b2 = head
    state = {
        **transform_state,
        "theta": np.asarray(theta, dtype=np.float64),
        "W1": np.asarray(W1, dtype=np.float64),
        "b1": np.asarray(b1, dtype=np.float64),
        "W2": np.asarray(W2, dtype=np.float64),
        "b2": np.asarray(b2, dtype=np.float64),
    }
    metadata = {
        "model_id": model_id,
        "qubits": n_qubits,
        "pca_components": n_qubits,
        "pca_solver": "randomized",
        "pca_random_state": SEED,
        "pca_fit_split": "TRAIN only",
        "scaler_fit_split": "TRAIN only",
        "input_map": "pi * tanh(StandardScaler(PCA_train_only) / 2)",
        "seed": SEED,
        "spsa_steps": 50,
        "shots": SHOTS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "loss": "cross-entropy",
        "optimizer": "SPSA on quantum parameters only",
        "ansatz": "3-layer RY/RZ data re-uploading with alternating nearest-neighbor CX",
        "readout": "one-hidden-layer MLP on X/Y/Z local expectations and neighbor correlations",
        "readout_hidden_size": circuit_info["hidden_size"],
        "readout_hidden_size_rule": "ceil(48 / n_qubits), derived from existing 8/12/16/20/24/32 schedule",
        "readout_fit_examples_per_class": 40,
        "readout_fit_split": "TRAIN only",
        "readout_training_iterations": 1500,
        "readout_learning_rate": 0.3,
        "readout_seed": SEED + 90000,
        "pca_explained_variance_ratio_sum": explained_variance,
        "pca_fit_seconds": pca_seconds,
        "readout_fit_seconds": head_seconds,
        "spsa_seconds": spsa_seconds,
        "completed_steps": len(history),
        "test_accessed": False,
        "ibm_jobs_submitted": False,
    }
    _save_checkpoint(model_dir, state, metadata)
    metrics, prediction_rows, _ = _predict(
        model_id,
        backend,
        circuit_info,
        validation_angles,
        y_validation,
        theta,
        head,
    )
    checkpoint_path = model_dir / "model_state.npz"
    model = {
        "model_id": model_id,
        "checkpoint_id": model_id,
        "n_qubits": n_qubits,
        "steps": 50,
        "state": state,
        "state_sha256": _sha256(checkpoint_path),
        "component_sha256": metadata["component_sha256"],
        "checkpoint_manifest_sha256": _sha256(model_dir / "checkpoint_manifest.json"),
    }
    training = {
        **metadata,
        "wall_seconds": time.perf_counter() - started,
        "metrics_validation_full650": metrics,
        "circuit_info": {
            key: value
            for key, value in circuit_info.items()
            if key not in {"circuits", "input_parameters", "quantum_parameters"}
        },
    }
    return model, training, prediction_rows, time.perf_counter() - started


def _load_completed_new_model(
    model_id: str,
    n_qubits: int,
    X_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], float]:
    model_dir = CAMPAIGN_DIR / "checkpoints" / model_id
    checkpoint_path = model_dir / "model_state.npz"
    manifest_path = model_dir / "checkpoint_manifest.json"
    checkpoint = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        checkpoint["model_id"] != model_id
        or checkpoint["qubits"] != n_qubits
        or checkpoint["seed"] != SEED
        or checkpoint["completed_steps"] != 50
        or checkpoint["test_accessed"]
        or checkpoint["ibm_jobs_submitted"]
        or _sha256(checkpoint_path) != checkpoint["checkpoint_sha256"]
    ):
        raise ValueError(f"{model_id} saved checkpoint is incomplete or inconsistent")
    with np.load(checkpoint_path, allow_pickle=False) as archive:
        state = {key: np.array(archive[key]) for key in archive.files}
    if checkpoint["component_sha256"] != {
        key: _array_sha256(value) for key, value in state.items()
    }:
        raise ValueError(f"{model_id} checkpoint component hashes do not match")
    backend, circuit_info = build_measurement_circuits(n_qubits)
    if (
        state["W1"].shape != (circuit_info["hidden_size"], circuit_info["readout_features"])
        or state["W2"].shape != (N_CLASSES, circuit_info["hidden_size"])
    ):
        raise ValueError(f"{model_id} saved MLP shape differs from its architecture")
    _, validation_angles, _, _, _ = _prepare_inputs(
        n_qubits,
        X_train,
        X_validation,
        frozen_state=state,
    )
    head = tuple(state[name] for name in ("W1", "b1", "W2", "b2"))
    metrics, predictions, _ = _predict(
        model_id,
        backend,
        circuit_info,
        validation_angles,
        y_validation,
        state["theta"],
        head,
    )
    model = {
        "model_id": model_id,
        "checkpoint_id": model_id,
        "n_qubits": n_qubits,
        "steps": 50,
        "state": state,
        "state_sha256": checkpoint["checkpoint_sha256"],
        "component_sha256": checkpoint["component_sha256"],
        "checkpoint_manifest_sha256": _sha256(manifest_path),
    }
    training = {
        **checkpoint,
        "metrics_validation_full650": metrics,
        "circuit_info": {
            key: value
            for key, value in circuit_info.items()
            if key not in {"circuits", "input_parameters", "quantum_parameters"}
        },
        "resumed_from_verified_checkpoint": True,
    }
    recorded_training_seconds = sum(
        float(checkpoint[key])
        for key in ("pca_fit_seconds", "readout_fit_seconds", "spsa_seconds")
    )
    return model, training, predictions, recorded_training_seconds


def _copy_frozen_model(
    model: dict[str, Any],
    y_validation: np.ndarray,
    circuit_info: dict[str, Any],
    resume: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    model_id = model["model_id"]
    source_dir = SCREENING_DIR / "checkpoints" / model["checkpoint_id"]
    destination = CAMPAIGN_DIR / "checkpoints" / model_id
    if destination.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite checkpoint in {destination}")
        for name in ("model_state.npz", "checkpoint_manifest.json"):
            if _sha256(destination / name) != _sha256(source_dir / name):
                raise ValueError(f"{model_id} resumed frozen checkpoint differs from source")
    else:
        destination.mkdir(parents=True, exist_ok=False)
        for name in ("model_state.npz", "checkpoint_manifest.json"):
            shutil.copy2(source_dir / name, destination / name)
    if _sha256(destination / "model_state.npz") != model["state_sha256"]:
        raise ValueError(f"{model_id} frozen checkpoint copy hash mismatch")

    n_qubits = int(model["n_qubits"])
    if (
        circuit_info["hidden_size"] != model["state"]["W1"].shape[0]
        or circuit_info["readout_features"] != model["state"]["W1"].shape[1]
    ):
        raise ValueError(f"{model_id} differs from the native readout schedule")
    metrics, rows = _frozen_prediction_rows(model, y_validation)
    return (
        model,
        {
            "model_id": model_id,
            "qubits": n_qubits,
            "pca_components": n_qubits,
            "seed": SEED,
            "spsa_steps": 50,
            "source": "frozen checkpoint from fast_screening; no retraining",
            "checkpoint_sha256": model["state_sha256"],
            "checkpoint_manifest_sha256": _sha256(
                destination / "checkpoint_manifest.json"
            ),
            "metrics_validation_full650": metrics,
            "circuit_info": {
                key: value
                for key, value in circuit_info.items()
                if key not in {"circuits", "input_parameters", "quantum_parameters"}
            },
        },
        rows,
    )


def _layout_summary(
    n_qubits: int,
    path: tuple[int, ...],
    qubits: dict[int, dict[str, float]],
    cz: dict[tuple[int, int], dict[str, float]],
) -> dict[str, Any]:
    selected = path[:n_qubits]
    qdata = [qubits[q] for q in selected]
    edges = [cz[tuple(sorted(pair))] for pair in zip(selected, selected[1:])]
    return {
        "layout": list(selected),
        "connected": True,
        "mean_readout_error": float(np.mean([item["readout_error"] for item in qdata])),
        "mean_sx_error": float(np.mean([item["sx_error"] for item in qdata])),
        "mean_T1_seconds": float(np.mean([item["T1_seconds"] for item in qdata])),
        "mean_T2_seconds": float(np.mean([item["T2_seconds"] for item in qdata])),
        "mean_sx_duration_seconds": float(
            np.mean([item["sx_duration_seconds"] for item in qdata])
        ),
        "mean_cz_error": float(np.mean([item["error"] for item in edges])),
        "mean_cz_duration_seconds": float(
            np.mean([item["duration_seconds"] for item in edges])
        ),
    }


def _estimate_resources(
    runtime: dict[str, Any],
    cost_by_model: dict[str, Any],
    models_to_submit: tuple[str, ...],
    backend: Any,
) -> dict[str, Any]:
    canary = runtime["canary"]
    executions = PUBS_PER_MODEL * SHOTS
    canary_shots = int(canary["shots"])
    usage_estimation = canary.get("job_usage_estimation")
    if not isinstance(usage_estimation, dict) or usage_estimation.get("quantum_seconds") is None:
        raise RuntimeError("IBM canary usage_estimation is unavailable")
    canary_estimate = (
        float(usage_estimation["quantum_seconds"]) * executions / canary_shots
    )
    canary_actual = float(canary["job_usage_seconds"]) * executions / canary_shots
    previous_usage = {"Q8_50": 30.0, "Q12_50": 31.0}
    previous_max = max(previous_usage.values())
    rep_delay_seconds = float(backend.default_rep_delay)
    reset_target = backend.target.get("reset")
    if reset_target is None:
        raise RuntimeError("Current Target has no reset duration")
    per_model = {}
    for model_id in models_to_submit:
        info = cost_by_model[model_id]
        layout = info["selected_layout"]
        reset_times = [
            float(reset_target[(q,)].duration)
            for q in layout
            if reset_target[(q,)] is not None
            and reset_target[(q,)].duration is not None
        ]
        if not reset_times:
            raise RuntimeError(f"No reset calibration for {model_id}")
        gate_time = float(info["gate_time_seconds_for_shots"])
        rep_delay = rep_delay_seconds * executions
        reset_time = max(reset_times) * executions
        target_doc_estimate = 2.0 + gate_time + rep_delay + reset_time
        historical_job_scaled = previous_max * executions / (780 * 128)
        estimates = {
            "canary_actual_scaled_seconds": canary_actual,
            "canary_usage_estimation_scaled_seconds": canary_estimate,
            "prior_physical_job_max_scaled_seconds": historical_job_scaled,
            "target_gate_time_seconds": gate_time,
            "target_runtime_documentation_estimate_seconds": target_doc_estimate,
        }
        per_model[model_id] = {
            **estimates,
            "conservative_estimate_seconds": max(estimates.values()),
            "conservative_estimate_ru_at_1_ru_per_minute": max(estimates.values()) / 60.0,
            "executions": executions,
            "pubs": PUBS_PER_MODEL,
            "shots_per_pub": SHOTS,
        }
    estimates_by_model = {
        model_id: float(info["conservative_estimate_seconds"])
        for model_id, info in per_model.items()
    }
    initial_usage = runtime["account_usage"]
    remaining_seconds = float(initial_usage["usage_remaining_seconds"])
    remaining_ru = float(initial_usage["usage_remaining_ru"])
    max_seconds = 0.8 * remaining_seconds
    max_ru = 0.8 * remaining_ru

    def fits(model_ids: tuple[str, ...]) -> bool:
        total_seconds = sum(estimates_by_model[model_id] for model_id in model_ids)
        return total_seconds <= max_seconds and total_seconds / 60.0 <= max_ru

    priority = tuple(model for model in PRIORITY_MODELS if model in models_to_submit)
    all_fit = fits(models_to_submit)
    if all_fit:
        selected = models_to_submit
    else:
        feasible = []
        for count in range(len(models_to_submit) + 1):
            for subset in itertools.combinations(models_to_submit, count):
                if fits(subset):
                    feasible.append(subset)
        if not feasible:
            selected = ()
        elif fits(priority):
            selected = max(
                feasible,
                key=lambda subset: (len(subset), len(set(subset) & set(priority))),
            )
        else:
            selected = max(
                feasible,
                key=lambda subset: (
                    len(subset),
                    len(set(subset) & set(priority)),
                    tuple(model in subset for model in priority),
                ),
            )
    selected = tuple(model_id for model_id in models_to_submit if model_id in selected)
    selected_seconds = sum(estimates_by_model[model_id] for model_id in selected)
    return {
        "resource_unit_equivalence": {
            "seconds_per_ru": 60,
            "status": "documented approximate equivalence for standard QPU workloads",
            "source": "https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview",
        },
        "historical_reference": {
            "canary_job_id": canary["job_id"],
            "canary_shots": canary_shots,
            "canary_actual_usage_seconds": canary["job_usage_seconds"],
            "canary_usage_estimation": usage_estimation,
            "Q8_previous_job_seconds": previous_usage["Q8_50"],
            "Q12_previous_job_seconds": previous_usage["Q12_50"],
        },
        "per_model": per_model,
        "unsubmitted_candidates": list(models_to_submit),
        "full_sweep": {
            "models": list(models_to_submit),
            "estimated_seconds": sum(estimates_by_model.values()),
            "estimated_ru": sum(estimates_by_model.values()) / 60.0,
            "available_seconds": remaining_seconds,
            "available_ru": remaining_ru,
            "max_seconds_after_20_percent_reserve": max_seconds,
            "max_ru_after_20_percent_reserve": max_ru,
            "fits_both_limits": all_fit,
        },
        "selected_plan": {
            "models": list(selected),
            "estimated_seconds": selected_seconds,
            "estimated_ru": selected_seconds / 60.0,
            "seconds_margin_after_estimate": remaining_seconds - selected_seconds,
            "ru_margin_after_estimate": remaining_ru - selected_seconds / 60.0,
            "seconds_gate_pass": selected_seconds <= max_seconds,
            "ru_gate_pass": selected_seconds / 60.0 <= max_ru,
            "selection_reason": (
                "Full integer sweep fits the 20% reserve."
                if all_fit
                else (
                    "Full sweep exceeds the 20% reserve; prioritized Q10/Q14/Q16 "
                    "and added other feasible models without displacing priority."
                )
            ),
        },
        "limit": (
            "Conservative per-model estimate is max(canary actual scaled, canary "
            "usage_estimation scaled, prior physical actual scaled, exact Target "
            "gate-time sum, IBM Runtime estimate including rep_delay/reset and 2 s "
            "per assumed sub-job). RU conversion is approximate, not a quoted job price."
        ),
    }


def _hash_tree(root: Path, excluded: set[str] | None = None) -> dict[str, str]:
    excluded = excluded or set()
    return {
        str(path.relative_to(root)).replace("\\", "/"): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and str(path.relative_to(root)).replace("\\", "/") not in excluded
    }


def _audit_reused_physical_points(
    previous_manifest: dict[str, Any],
    previous_integrity: dict[str, Any],
    frozen_by_id: dict[str, dict[str, Any]],
    selected_rows: list[int],
    y_validation: np.ndarray,
) -> dict[str, Any]:
    expected_jobs = {
        "Q8_50": "dc4v75lhdvas73bqe010",
        "Q12_50": "dc4v7l6q4uuc73a9hrgg",
    }
    if (
        previous_manifest["backend"] != BACKEND_NAME
        or previous_manifest["instance"] != INSTANCE_NAME
        or previous_manifest["dataset_id"] != "QNIM_Q1_6_DATASET_V2_PCA64"
        or previous_manifest["campaign_totals"]["shots_per_pub"] != SHOTS
    ):
        raise ValueError("Historical physical points use an incompatible protocol")
    integrity = previous_integrity["input_hashes_and_checks"]
    if (
        previous_integrity["test_accessed"]
        or previous_integrity["q16_raw_counts_present"]
        or integrity["dataset_manifest_sha256"]
        != previous_manifest["dataset_manifest_sha256"]
    ):
        raise ValueError("Historical integrity record does not support safe point reuse")
    raw_counts = integrity["raw_counts"]
    qpy_models = integrity["qpy_and_model_components"]
    model_entries = {item["model_id"]: item for item in previous_manifest["models"]}
    selected_set = set(selected_rows)
    labels_by_row = {row: int(y_validation[row]) for row in selected_rows}
    predictions_path = PREVIOUS_RUN / "PHYSICAL_SCALING_PREDICTIONS.csv"
    with predictions_path.open(encoding="utf-8", newline="") as stream:
        prediction_rows = list(csv.DictReader(stream))

    audit: dict[str, Any] = {}
    for model_id, expected_job_id in expected_jobs.items():
        model = model_entries[model_id]
        frozen = frozen_by_id[model_id]
        raw_meta = raw_counts[model_id]
        qpy_meta = qpy_models[model_id]
        record_path = PREVIOUS_RUN / f"{model_id}_JOB_RECORD.json"
        raw_path = ROOT / Path(raw_meta["path"])
        if (
            model["n_qubits"] != int(model_id[1:].split("_")[0])
            or len(model["pubs"]) != PUBS_PER_MODEL
            or model["seed"] != SEED
            or model["steps"] != 50
            or model["checkpoint_sha256"] != frozen["state_sha256"]
            or raw_meta["job_id"] != expected_job_id
            or raw_meta["pubs_verified"] != PUBS_PER_MODEL
            or raw_meta["shots_verified"] != PUBS_PER_MODEL * SHOTS
            or qpy_meta["checkpoint_sha256"] != frozen["state_sha256"]
            or qpy_meta["checkpoint_manifest_sha256"]
            != frozen["checkpoint_manifest_sha256"]
            or qpy_meta["qpy_files_verified"] != PUBS_PER_MODEL
            or len(qpy_meta["qpy_sha256_values_from_frozen_manifest"])
            != PUBS_PER_MODEL
            or set(qpy_meta["qpy_sha256_values_from_frozen_manifest"])
            != {entry["qpy_sha256"] for entry in model["pubs"]}
            or not record_path.is_file()
            or _sha256(record_path) != raw_meta["job_record_sha256"]
            or not raw_path.is_file()
            or _sha256(raw_path) != raw_meta["sha256"]
        ):
            raise ValueError(f"{model_id} historical physical provenance failed integrity checks")

        job_record = json.loads(record_path.read_text(encoding="utf-8"))
        if (
            job_record["job_id"] != expected_job_id
            or job_record["model_id"] != model_id
            or job_record["final_status"] != "DONE"
            or job_record["pubs_received"] != PUBS_PER_MODEL
            or job_record["shots_per_pub"] != SHOTS
            or job_record["shots_received_total"] != PUBS_PER_MODEL * SHOTS
            or job_record["raw_counts_sha256"] != raw_meta["sha256"]
        ):
            raise ValueError(f"{model_id} historical job record is incomplete or inconsistent")

        with raw_path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        expected_pairs = {
            (row, basis) for row in selected_rows for basis in READOUT_BASES
        }
        actual_pairs = {(int(row["validation_row"]), row["basis"]) for row in rows}
        if len(rows) != PUBS_PER_MODEL or actual_pairs != expected_pairs:
            raise ValueError(f"{model_id} raw counts do not cover the frozen 260x3 design")
        for row in rows:
            row_index = int(row["validation_row"])
            pub_index = int(row["pub_index"])
            expected_pub = model["pubs"][pub_index]
            if (
                row["model_id"] != model_id
                or row["job_id"] != expected_job_id
                or row["example_id"] != f"val_{row_index:04d}"
                or int(row["true_label"]) != labels_by_row[row_index]
                or int(row["class_id"]) != labels_by_row[row_index]
                or int(row["shots_requested"]) != SHOTS
                or int(row["shots_observed"]) != SHOTS
                or sum(int(count) for count in row["counts"].values()) != SHOTS
                or expected_pub["pub_index"] != pub_index
                or expected_pub["validation_row"] != row_index
                or expected_pub["basis"] != row["basis"]
                or expected_pub["class_id"] != labels_by_row[row_index]
                or expected_pub["shots"] != SHOTS
                or expected_pub["qpy_sha256"] != row["qpy_sha256"]
            ):
                raise ValueError(f"{model_id} raw-count provenance mismatch at PUB {pub_index}")

        physical_predictions = [
            row
            for row in prediction_rows
            if row["model_id"] == model_id
        ]
        if (
            len(physical_predictions) != N_EXAMPLES
            or {int(row["validation_row"]) for row in physical_predictions}
            != selected_set
            or any(
                row["physical_status"] != "RESULTS_AVAILABLE"
                or int(row["true_label"]) != labels_by_row[int(row["validation_row"])]
                for row in physical_predictions
            )
        ):
            raise ValueError(f"{model_id} historical predictions do not match the frozen selection")

        audit[model_id] = {
            "job_id": expected_job_id,
            "job_status": "DONE",
            "checkpoint_sha256": frozen["state_sha256"],
            "job_record_sha256": _sha256(record_path),
            "raw_counts_sha256": _sha256(raw_path),
            "pubs_verified": len(rows),
            "shots_verified": sum(int(row["shots_observed"]) for row in rows),
            "selected_rows_verified": len(selected_set),
            "bases_verified": list(READOUT_BASES),
        }
    return audit


def _validate_partial_campaign(
    frozen_by_id: dict[str, dict[str, Any]],
) -> Path:
    partial_csv = CAMPAIGN_DIR / "QNIM_SCALING_AER_REFERENCE_PREDICTIONS.csv"
    expected_directories = {
        "circuits",
        "checkpoints",
        "training_logs",
        "executions",
        "calibration",
    }
    if not CAMPAIGN_DIR.is_dir() or {
        path.name for path in CAMPAIGN_DIR.iterdir() if path.is_dir()
    } != expected_directories:
        raise FileExistsError(f"Existing campaign is not a recognized resumable attempt: {CAMPAIGN_DIR}")
    files = [path for path in CAMPAIGN_DIR.iterdir() if path.is_file()]
    if files != [partial_csv] or not partial_csv.is_file():
        raise FileExistsError(f"Refusing to overwrite existing campaign artifacts in {CAMPAIGN_DIR}")
    with partial_csv.open(encoding="utf-8", newline="") as stream:
        partial_rows = list(csv.DictReader(stream))
    if len(partial_rows) != N_EXAMPLES or any(
        row["model_id"] != "Q8_50" for row in partial_rows
    ):
        raise ValueError("Existing partial prediction file does not match the known failed write")

    expected_logs = {
        f"{model_id}_TRAINING.csv" for model_id in LOCAL_TRAINED_MODEL_IDS
    }
    if {
        path.name for path in (CAMPAIGN_DIR / "training_logs").iterdir()
    } != expected_logs:
        raise FileExistsError("Training logs are incomplete; refusing unsafe resume")
    for model_id in MODEL_IDS:
        model_dir = CAMPAIGN_DIR / "checkpoints" / model_id
        checkpoint_path = model_dir / "model_state.npz"
        manifest_path = model_dir / "checkpoint_manifest.json"
        if not checkpoint_path.is_file() or not manifest_path.is_file():
            raise FileExistsError(f"{model_id} checkpoint is incomplete; refusing resume")
        checkpoint = json.loads(manifest_path.read_text(encoding="utf-8"))
        if _sha256(checkpoint_path) != checkpoint["checkpoint_sha256"]:
            raise ValueError(f"{model_id} checkpoint hash mismatch; refusing resume")
        if model_id in frozen_by_id:
            source = SCREENING_DIR / "checkpoints" / frozen_by_id[model_id]["checkpoint_id"]
            if _sha256(checkpoint_path) != frozen_by_id[model_id]["state_sha256"]:
                raise ValueError(f"{model_id} frozen checkpoint differs from source")
            for name in ("model_state.npz", "checkpoint_manifest.json"):
                if _sha256(model_dir / name) != _sha256(source / name):
                    raise ValueError(f"{model_id} frozen checkpoint copy differs from source")
        else:
            if (
                checkpoint["model_id"] != model_id
                or checkpoint["seed"] != SEED
                or checkpoint["completed_steps"] != 50
                or checkpoint["test_accessed"]
                or checkpoint["ibm_jobs_submitted"]
            ):
                raise ValueError(f"{model_id} training checkpoint is not complete and local-only")
            log_path = CAMPAIGN_DIR / "training_logs" / f"{model_id}_TRAINING.csv"
            with log_path.open(encoding="utf-8", newline="") as stream:
                history = list(csv.DictReader(stream))
            if len(history) != 50 or int(history[-1]["step"]) != 50:
                raise ValueError(f"{model_id} training log is incomplete; refusing resume")
    if any(path.is_file() for path in (CAMPAIGN_DIR / "circuits").rglob("*")):
        raise FileExistsError("Compiled circuit files already exist; refusing to recompile")
    if any(
        path.is_file()
        for folder in ("executions", "calibration")
        for path in (CAMPAIGN_DIR / folder).rglob("*")
    ):
        raise FileExistsError("Unexpected preflight/execution artifacts; refusing resume")
    return partial_csv


def prepare_campaign() -> Path:
    train_X, train_y, train_integrity = load_train_only()
    X_validation, y_validation, frozen_models, dataset_manifest, screening_integrity = (
        _load_dataset_and_models()
    )
    previous_manifest_path = PREVIOUS_DIR / "QNIM_PHYSICAL_SCALING_CIRCUIT_MANIFEST.json"
    previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
    previous_integrity_path = PREVIOUS_RUN / "PHYSICAL_SCALING_INTEGRITY.json"
    previous_integrity = json.loads(previous_integrity_path.read_text(encoding="utf-8"))
    selected_rows = previous_manifest["validation_selection"]["rows"]
    labels_selected = y_validation[selected_rows]
    if (
        len(selected_rows) != N_EXAMPLES
        or selected_rows != sorted(set(selected_rows))
        or not np.array_equal(
            np.bincount(labels_selected, minlength=N_CLASSES),
            np.full(N_CLASSES, EXAMPLES_PER_CLASS),
        )
    ):
        raise ValueError("Frozen 260-row validation selection is invalid")
    if previous_manifest["dataset_manifest_sha256"] != train_integrity["dataset_manifest_sha256"]:
        raise ValueError("Previous campaign used a different V2 dataset manifest")
    if train_integrity["test_accessed"] or dataset_manifest.get("dataset_id") != "QNIM_Q1_6_DATASET_V2_PCA64":
        raise ValueError("Unexpected dataset or TEST access in source integrity")
    frozen_by_id = {model["model_id"]: model for model in frozen_models}
    historical_audit = _audit_reused_physical_points(
        previous_manifest,
        previous_integrity,
        frozen_by_id,
        selected_rows,
        y_validation,
    )

    resuming = CAMPAIGN_DIR.exists()
    model_records: dict[str, dict[str, Any]] = {}
    model_metadata: list[dict[str, Any]] = []
    aer_full_rows: list[dict[str, Any]] = []
    training_times = {}
    training_started = time.perf_counter()
    preserved_partial_name = None
    if resuming:
        partial_csv = _validate_partial_campaign(frozen_by_id)
        preserved_partial = partial_csv.with_name(
            "QNIM_SCALING_AER_REFERENCE_PREDICTIONS_FAILED_ATTEMPT_01.csv"
        )
        if preserved_partial.exists():
            raise FileExistsError(f"Refusing to overwrite preserved partial file: {preserved_partial}")
        partial_csv.rename(preserved_partial)
        preserved_partial_name = preserved_partial.name
        print("Resuming from verified local checkpoints; preserved the failed partial CSV.", flush=True)
    else:
        CAMPAIGN_DIR.mkdir(parents=True, exist_ok=False)
        for name in ("circuits", "checkpoints", "training_logs", "executions", "calibration"):
            (CAMPAIGN_DIR / name).mkdir()
    print("Integrity preflight PASS: TRAIN=2600, VALIDATION=650, TEST not accessed.", flush=True)

    for n_qubits in range(8, 17):
        model_id = f"Q{n_qubits}_50"
        _, circuit_info = build_measurement_circuits(n_qubits)
        if model_id in frozen_by_id:
            model, metadata, full_predictions = _copy_frozen_model(
                frozen_by_id[model_id],
                y_validation,
                circuit_info,
                resume=resuming,
            )
            metadata["checkpoint_sha256"] = model["state_sha256"]
            metadata["readout_hidden_size"] = circuit_info["hidden_size"]
            metadata["readout_hidden_size_rule"] = "existing frozen checkpoint"
            metadata["checkpoint_source"] = (
                "fast_screening frozen model; verified; no retraining"
            )
            model_records[model_id] = model
            model_metadata.append(metadata)
            aer_full_rows.extend(full_predictions)
        else:
            if resuming:
                model, metadata, full_predictions, wall_seconds = _load_completed_new_model(
                    model_id, n_qubits, train_X, X_validation, y_validation
                )
                training_times[model_id] = wall_seconds
            else:
                model, metadata, full_predictions, wall_seconds = _train_new_model(
                    model_id,
                    n_qubits,
                    train_X,
                    train_y,
                    X_validation,
                    y_validation,
                )
                training_times[model_id] = wall_seconds
            metadata["checkpoint_source"] = "new local seed-42 TRAIN-only training"
            model_records[model_id] = model
            model_metadata.append(metadata)
            aer_full_rows.extend(full_predictions)
        if circuit_info["hidden_size"] != model_records[model_id]["state"]["W1"].shape[0]:
            raise ValueError(f"{model_id} frozen/trained readout size is inconsistent")
        print(
            f"{model_id}: checkpoint verified; hidden={circuit_info['hidden_size']}; "
            f"model_hash={model_records[model_id]['state_sha256']}",
            flush=True,
        )

    if tuple(model_records) != MODEL_IDS:
        raise RuntimeError("Campaign model ordering/coverage is incomplete")
    if len(aer_full_rows) != 9 * 650:
        raise RuntimeError("Expected 650 Aer/MPS reference predictions per model")

    aer_selected_rows = [
        row for row in aer_full_rows if row["validation_row"] in set(selected_rows)
    ]
    _write_csv(
        CAMPAIGN_DIR / "QNIM_SCALING_AER_REFERENCE_PREDICTIONS.csv",
        aer_selected_rows,
        [
            "model_id",
            "validation_row",
            "example_id",
            "true_label",
            "predicted_label",
            "correct",
            "true_label_probability",
            "prediction_confidence",
            *[f"probability_class_{i:02d}" for i in range(N_CLASSES)],
        ],
    )
    _write_csv(
        CAMPAIGN_DIR / "QNIM_SCALING_MODEL_TRAINING_LOGS.csv",
        [
            row
            for path in sorted((CAMPAIGN_DIR / "training_logs").glob("*.csv"))
            for row in csv.DictReader(path.open(encoding="utf-8", newline=""))
        ],
        [
            "model_id",
            "step",
            "loss_plus",
            "loss_minus",
            "paired_loss",
            "update_norm",
            "theta_norm",
            "elapsed_seconds",
        ],
    )

    service = _connect_runtime()
    backend = service.backend(BACKEND_NAME)
    runtime = _runtime_preflight(service, backend)
    if not runtime["backend"]["operational"] or runtime["backend"]["pending_jobs_returned_by_service"]:
        raise RuntimeError("Live Runtime preflight failed: backend unavailable or pending jobs exist")
    qubits, cz = _calibration_maps(backend)
    coupling = {
        tuple(sorted((int(left), int(right))))
        for left, right in backend.coupling_map.get_edges()
    }
    layout_summaries = {}
    layouts = {}
    for n_qubits in range(8, 17):
        model_meta = {"model_id": f"Q{n_qubits}_50", "physical_layout": list(LAYOUT_PATH[:n_qubits])}
        _check_calibration(model_meta, qubits, cz)
        edges = [
            tuple(sorted(edge))
            for edge in zip(LAYOUT_PATH[:n_qubits], LAYOUT_PATH[1:n_qubits])
        ]
        if any(edge not in coupling for edge in edges):
            raise RuntimeError(f"Q{n_qubits} previous layout prefix is disconnected")
        layouts[f"Q{n_qubits}"] = list(LAYOUT_PATH[:n_qubits])
        layout_summaries[model_meta["model_id"]] = _layout_summary(
            n_qubits, LAYOUT_PATH, qubits, cz
        )

    calibration_snapshot = _current_target_snapshot(backend)
    calibration_snapshot.update(
        {
            "instance_alias": INSTANCE_NAME,
            "layout_source": "verified nested prefix of the previously used Q16 route",
            "layouts_by_model": layout_summaries,
            "sampler_initialized": False,
            "jobs_submitted": False,
        }
    )
    _write_json(CAMPAIGN_DIR / "QNIM_SCALING_CALIBRATION.json", calibration_snapshot)

    models_to_compile = [
        {
            key: model_records[f"Q{n}_50"][key]
            for key in ("model_id", "n_qubits", "state", "state_sha256")
        }
        for n in range(8, 17)
        if n not in (8, 12)
    ]
    entries_by_model, cost_by_model = _compile_models(
        backend,
        models_to_compile,
        X_validation,
        y_validation,
        selected_rows,
        layouts,
        output_root=CAMPAIGN_DIR,
    )
    limits = _check_job_limits(entries_by_model, backend)

    manifest_models = []
    for meta in model_metadata:
        model_id = meta["model_id"]
        n_qubits = int(meta["qubits"])
        model = model_records[model_id]
        info = meta.get("circuit_info") or build_measurement_circuits(n_qubits)[1]
        entry = {
            "model_id": model_id,
            "qubits": n_qubits,
            "pca_components": n_qubits,
            "seed": SEED,
            "spsa_steps": 50,
            "checkpoint_sha256": model["state_sha256"],
            "checkpoint_manifest_sha256": model["checkpoint_manifest_sha256"],
            "component_sha256": model["component_sha256"],
            "readout_hidden_size": int(info["hidden_size"]),
            "readout_hidden_size_rule": meta.get(
                "readout_hidden_size_rule",
                "ceil(48 / n_qubits), reproduces existing supported sizes",
            ),
            "readout_features": readout_feature_count(n_qubits),
            "quantum_parameters": int(info["n_quantum_parameters"]),
            "readout_parameters": mlp_parameter_count(
                readout_feature_count(n_qubits),
                N_CLASSES,
                int(info["hidden_size"]),
            ),
            "total_trainable_parameters": int(info["total_trainable_parameters"]),
            "logical_state_preparation_depth": int(info["state_preparation_depth"]),
            "logical_gate_counts": info["gate_counts"],
            "entanglement": "alternating nearest-neighbor CX (even/odd brickwork), 3 re-upload layers",
            "checkpoint_source": meta["checkpoint_source"],
            "aer_full_validation_metrics": meta["metrics_validation_full650"],
            "physical_layout": layouts[f"Q{n_qubits}"],
            "compiled_pubs": entries_by_model.get(model_id, []),
            "compiled_cost": cost_by_model.get(model_id),
        }
        if model_id in {"Q8_50", "Q12_50"}:
            entry["physical_result_reused_from_job"] = (
                "dc4v75lhdvas73bqe010"
                if model_id == "Q8_50"
                else "dc4v7l6q4uuc73a9hrgg"
            )
            entry["physical_layout"] = next(
                item["physical_layout"]
                for item in previous_manifest["models"]
                if item["model_id"] == model_id
            )
            entry["compiled_pubs"] = []
        manifest_models.append(entry)
    model_manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign": "QNIM physical integer scaling sweep Q8-Q16",
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_manifest_sha256": train_integrity["dataset_manifest_sha256"],
        "train_only_integrity": train_integrity,
        "screening_integrity": screening_integrity,
        "historical_physical_point_audit": historical_audit,
        "validation_selection": {
            "source_manifest_sha256": _sha256(previous_manifest_path),
            "seed": previous_manifest["validation_selection"]["seed"],
            "rows": selected_rows,
            "examples": N_EXAMPLES,
            "examples_per_class": EXAMPLES_PER_CLASS,
            "class_counts": [EXAMPLES_PER_CLASS] * N_CLASSES,
            "selected_before_physical_results": True,
        },
        "test_accessed": False,
        "models": manifest_models,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }
    _write_json(CAMPAIGN_DIR / "QNIM_SCALING_MODEL_MANIFEST.json", model_manifest)

    estimates = _estimate_resources(
        runtime,
        cost_by_model,
        NEW_MODEL_IDS,
        backend,
    )
    runtime["budget_estimates"] = estimates
    runtime["job_limits"] = limits
    runtime["calibration_snapshot_sha256"] = _sha256(
        CAMPAIGN_DIR / "QNIM_SCALING_CALIBRATION.json"
    )
    runtime["model_training_seconds"] = training_times
    runtime["local_preparation_wall_seconds"] = time.perf_counter() - training_started
    runtime["sampler_initialized"] = False
    runtime["sampler_run_called"] = False
    runtime["jobs_submitted"] = False
    runtime["test_accessed"] = False
    _write_json(CAMPAIGN_DIR / "QNIM_SCALING_PREFLIGHT.json", runtime)

    circuit_manifest = {
        "backend": BACKEND_NAME,
        "instance": INSTANCE_NAME,
        "shots_per_pub": SHOTS,
        "pubs_per_model": PUBS_PER_MODEL,
        "readout_bases_order": list(READOUT_BASES),
        "validation_selection": model_manifest["validation_selection"],
        "models": [
            {
                "model_id": model["model_id"],
                "n_qubits": model["qubits"],
                "checkpoint_sha256": model["checkpoint_sha256"],
                "layout": model["physical_layout"],
                "pubs": model["compiled_pubs"],
            }
            for model in manifest_models
        ],
        "total_compiled_pubs": sum(
            len(model["compiled_pubs"]) for model in manifest_models
        ),
        "sampler_initialized": False,
        "jobs_submitted": False,
    }
    _write_json(CAMPAIGN_DIR / "QNIM_SCALING_CIRCUIT_MANIFEST.json", circuit_manifest)
    _write_json(
        CAMPAIGN_DIR / "QNIM_SCALING_RESOURCE_USAGE.json",
        {
            "pre_execution": {
                "quota": runtime["account_usage"],
                "budget_estimates": estimates,
                "pending_jobs": runtime["backend"]["pending_jobs_returned_by_service"],
                "backend_operational": runtime["backend"]["operational"],
            },
            "jobs": {},
            "campaign_actual_totals": None,
        },
    )
    ledger_path = CAMPAIGN_DIR / "QNIM_SCALING_JOB_LEDGER.jsonl"
    with ledger_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "event": "PREFLIGHT_COMPLETE",
                    "selected_models": estimates["selected_plan"]["models"],
                    "no_jobs_submitted": True,
                    "q16_previous_result_recovery": {
                        "status": "not_recoverable",
                        "job_id": "dc4v845hdvas73bqe1i0",
                        "runtime_error_code": 1319,
                        "result_count_file_present": False,
                    },
                },
                sort_keys=True,
            )
            + "\n"
        )
        stream.flush()

    preflight_report = [
        "# QNIM integer-sweep preparation and preflight",
        "",
        f"- Backend: `{BACKEND_NAME}`, instance `{INSTANCE_NAME}`.",
        "- Dataset: QNIM_Q1_6_DATASET_V2_PCA64; 2,600 TRAIN, 650 VALIDATION; TEST not accessed.",
        "- The Q8/Q12 physical points are reused after exact row, label, job, raw-hash and 780-PUB checks.",
        "- Prior Q16 job result recovery: unavailable (terminal ERROR 1319; `job.result()` retrieval failed; no raw-count artifact).",
        f"- Current selected physical submissions: {', '.join(estimates['selected_plan']['models']) or 'none'}.",
        f"- Full remaining sweep estimate: {estimates['full_sweep']['estimated_seconds']:.2f} s / {estimates['full_sweep']['estimated_ru']:.3f} RU; 20%-reserve limits {estimates['full_sweep']['max_seconds_after_20_percent_reserve']:.2f} s / {estimates['full_sweep']['max_ru_after_20_percent_reserve']:.3f} RU.",
        f"- Selected plan estimate: {estimates['selected_plan']['estimated_seconds']:.2f} s / {estimates['selected_plan']['estimated_ru']:.3f} RU; gates: seconds={estimates['selected_plan']['seconds_gate_pass']}, RU={estimates['selected_plan']['ru_gate_pass']}.",
        "- Q9/Q10/Q11/Q13/Q14/Q15 were trained locally with 50 SPSA steps, seed 42, TRAIN-only PCA/scaling/readout fit. Q16 reused its frozen checkpoint.",
        "- Readout hidden-width extension: ceil(48/n), which reproduces all existing supported 8/12/16/20/24/32 widths; no per-size hyperparameter search.",
        "- QPY circuits were compiled against the current Target for all non-reused sizes; no Sampler was initialized and no job was submitted by this preparation script.",
        *(
            [f"- Preserved the failed partial preparation CSV as `{preserved_partial_name}`; it is not used as data."]
            if preserved_partial_name
            else []
        ),
        "",
    ]
    (CAMPAIGN_DIR / "QNIM_SCALING_PREPARATION_REPORT.md").write_text(
        "\n".join(preflight_report), encoding="utf-8"
    )

    files = _hash_tree(CAMPAIGN_DIR, {"QNIM_SCALING_INTEGRITY.json"})
    integrity = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files_sha256": files,
        "source_hashes": {
            "previous_circuit_manifest_sha256": _sha256(previous_manifest_path),
            "previous_integrity_sha256": _sha256(
                previous_integrity_path
            ),
            "dataset_manifest_sha256": train_integrity["dataset_manifest_sha256"],
            "screening_integrity_sha256": _sha256(
                SCREENING_DIR / "QNIM_FAST_SCALING_INTEGRITY.json"
            ),
        },
        "total_compiled_qpy": circuit_manifest["total_compiled_pubs"],
        "test_accessed": False,
        "sampler_initialized": False,
        "jobs_submitted": False,
        "integrity_file_excludes_its_own_hash": True,
    }
    _write_json(CAMPAIGN_DIR / "QNIM_SCALING_INTEGRITY.json", integrity)
    print(
        json.dumps(
            {
                "campaign_dir": str(CAMPAIGN_DIR),
                "models_trained": list(training_times),
                "models_reused": ["Q8_50", "Q12_50", "Q16_50"],
                "compiled_pubs": circuit_manifest["total_compiled_pubs"],
                "selected_physical_jobs": estimates["selected_plan"]["models"],
                "estimate_seconds": estimates["selected_plan"]["estimated_seconds"],
                "estimate_ru": estimates["selected_plan"]["estimated_ru"],
                "no_sampler_or_jobs": True,
            },
            indent=2,
        ),
        flush=True,
    )
    return CAMPAIGN_DIR


if __name__ == "__main__":
    prepare_campaign()
