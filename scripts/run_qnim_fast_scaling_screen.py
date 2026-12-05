"""Run the local, fixed-seed Q8/Q12/Q16 fast scaling comparison."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import qiskit
import qiskit_aer
import sklearn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    N_CLASSES,
    _fit_head,
    _head_probabilities,
    _metrics,
    _simulate_readout,
    build_measurement_circuits,
)
from scripts.train_qnim_q8_hw_v1 import (  # noqa: E402
    _array_sha256,
    _load_train_and_validation,
    _sha256_file,
    _transform,
)

SEED = 42
SHOTS = 128
BATCH_SIZE = 16
LEARNING_RATE = 0.01
EVALUATION_SEED = 700042
BOOTSTRAP_REPLICATES = 10_000
DATASET_DIR = ROOT / "results" / "scaling_study" / "qnim_q1_6_dataset_v2_pca64"
Q8_SOURCE_DIR = (
    ROOT / "results" / "hardware_research" / "qnim_v2_real_qpu" / "q8_first_hardware"
)
OUTPUT_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "q8_scaling"
    / "fast_screening"
)
LABELS = np.arange(N_CLASSES, dtype=np.int64)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _load_frozen_q8() -> tuple[dict[str, np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    manifest_path = Q8_SOURCE_DIR / "Q8_MODEL_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    state_path = Q8_SOURCE_DIR / manifest["model_state_file"]
    curve_path = Q8_SOURCE_DIR / "q8_training_curve.json"
    expected_state_hash = manifest["model_state_sha256"]
    if _sha256_file(state_path) != expected_state_hash:
        raise ValueError("Frozen Q8-50 model-state file hash mismatch")
    if manifest["seed"] != SEED or manifest["training"]["steps"] != 50:
        raise ValueError("Frozen Q8 checkpoint is not the expected seed-42 Q8-50")
    if manifest["training"]["shots"] != SHOTS:
        raise ValueError("Frozen Q8 checkpoint uses unexpected training shots")
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    if len(curve) != 50 or [row["step"] for row in curve] != list(range(1, 51)):
        raise ValueError("Frozen Q8 training curve does not contain steps 1 through 50")
    with np.load(state_path, allow_pickle=False) as archive:
        state = {name: archive[name].copy() for name in archive.files}
    for name, expected in manifest["component_sha256"].items():
        if _array_sha256(state[name]) != expected:
            raise ValueError(f"Frozen Q8 component hash mismatch: {name}")
    expected_shapes = {
        "pca_mean": (16_384,),
        "pca_components": (8, 16_384),
        "scaler_mean": (8,),
        "scaler_scale": (8,),
        "theta": (48,),
        "W1": (6, 45),
        "b1": (6,),
        "W2": (13, 6),
        "b2": (13,),
    }
    if any(state[name].shape != shape for name, shape in expected_shapes.items()):
        raise ValueError("Frozen Q8 checkpoint has unexpected array dimensions")
    return state, manifest, curve


def _prepare_inputs(
    n_qubits: int,
    X_train: np.ndarray,
    X_validation: np.ndarray,
    frozen_state: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], float, float]:
    start = time.perf_counter()
    if frozen_state is not None:
        state = {
            key: frozen_state[key].copy()
            for key in ("pca_mean", "pca_components", "scaler_mean", "scaler_scale")
        }
        _, train_angles = _transform(
            X_train, state["pca_mean"], state["pca_components"],
            state["scaler_mean"], state["scaler_scale"],
        )
        _, validation_angles = _transform(
            X_validation, state["pca_mean"], state["pca_components"],
            state["scaler_mean"], state["scaler_scale"],
        )
        return train_angles, validation_angles, state, time.perf_counter() - start, 0.0

    pca = PCA(n_components=n_qubits, svd_solver="randomized", random_state=SEED)
    train_pca = pca.fit_transform(X_train)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_pca)
    validation_pca = pca.transform(X_validation)
    validation_scaled = scaler.transform(validation_pca)
    train_angles = np.pi * np.tanh(train_scaled / 2.0)
    validation_angles = np.pi * np.tanh(validation_scaled / 2.0)
    state = {
        "pca_mean": np.asarray(pca.mean_, dtype=np.float64),
        "pca_components": np.asarray(pca.components_, dtype=np.float64),
        "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64),
    }
    if not np.isfinite(train_angles).all() or not np.isfinite(validation_angles).all():
        raise ValueError(f"Q{n_qubits} preprocessing produced non-finite angles")
    return (
        train_angles,
        validation_angles,
        state,
        time.perf_counter() - start,
        float(pca.explained_variance_ratio_.sum()),
    )


def _head_indices(labels: np.ndarray) -> np.ndarray:
    selected = np.concatenate(
        [
            np.random.default_rng(SEED + class_id).choice(
                np.flatnonzero(labels == class_id), 40, replace=False
            )
            for class_id in LABELS
        ]
    )
    return np.sort(selected).astype(np.int64)


def _fit_new_head(
    backend: Any,
    circuit_info: dict[str, Any],
    train_angles: np.ndarray,
    train_labels: np.ndarray,
) -> tuple[tuple[np.ndarray, ...], float]:
    started = time.perf_counter()
    indices = _head_indices(train_labels)
    theta = np.random.default_rng(SEED + 1000).normal(
        0.0, 0.05, circuit_info["n_quantum_parameters"]
    )
    features = _simulate_readout(
        backend,
        circuit_info,
        train_angles[indices, : circuit_info["n_qubits"]],
        theta,
        SHOTS,
        SEED + 80000,
    )
    head = _fit_head(
        features,
        train_labels[indices],
        circuit_info["hidden_size"],
        SEED + 90000,
    )
    return head, time.perf_counter() - started


def _evaluate_loss(
    backend: Any,
    circuit_info: dict[str, Any],
    train_angles: np.ndarray,
    train_labels: np.ndarray,
    head: tuple[np.ndarray, ...],
    indices: np.ndarray,
    theta: np.ndarray,
    shots: int,
    simulator_seed: int,
) -> float:
    features = _simulate_readout(
        backend,
        circuit_info,
        train_angles[indices, : circuit_info["n_qubits"]],
        theta,
        shots,
        simulator_seed,
    )
    probabilities = _head_probabilities(features, head)
    return float(
        -np.log(
            np.clip(
                probabilities[np.arange(len(indices)), train_labels[indices]],
                1e-12,
                1.0,
            )
        ).mean()
    )


def _train_theta(
    model_id: str,
    backend: Any,
    circuit_info: dict[str, Any],
    train_angles: np.ndarray,
    train_labels: np.ndarray,
    head: tuple[np.ndarray, ...],
    steps: int,
    progress_callback: Any,
) -> tuple[np.ndarray, list[dict[str, Any]], float]:
    theta = np.random.default_rng(SEED + 1000).normal(
        0.0, 0.05, circuit_info["n_quantum_parameters"]
    )
    rng = np.random.default_rng(SEED + 50000)
    simulator_seed = SEED + 100000
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        indices = rng.choice(len(train_labels), BATCH_SIZE, replace=False)
        delta = rng.choice(np.array([-1.0, 1.0]), theta.size)
        c_k = 0.1 / step**0.101
        a_k = LEARNING_RATE / step**0.602
        loss_plus = _evaluate_loss(
            backend, circuit_info, train_angles, train_labels, head,
            indices, theta + c_k * delta, SHOTS, simulator_seed,
        )
        loss_minus = _evaluate_loss(
            backend, circuit_info, train_angles, train_labels, head,
            indices, theta - c_k * delta, SHOTS, simulator_seed + 1000,
        )
        update = -a_k * ((loss_plus - loss_minus) / (2.0 * c_k)) * delta
        theta += update
        row = {
            "model_id": model_id,
            "step": step,
            "loss_plus": loss_plus,
            "loss_minus": loss_minus,
            "paired_loss": (loss_plus + loss_minus) / 2.0,
            "update_norm": float(np.linalg.norm(update)),
            "theta_norm": float(np.linalg.norm(theta)),
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        simulator_seed += 2000
        if step % 10 == 0 or step == steps:
            progress_callback(step, theta, history)
            print(
                f"{model_id}: step {step}/{steps}, "
                f"paired_loss={row['paired_loss']:.6f}, "
                f"elapsed={row['elapsed_seconds']:.1f}s",
                flush=True,
            )
    return theta, history, time.perf_counter() - started


def _predict(
    model_id: str,
    backend: Any,
    circuit_info: dict[str, Any],
    validation_angles: np.ndarray,
    labels: np.ndarray,
    theta: np.ndarray,
    head: tuple[np.ndarray, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    features = _simulate_readout(
        backend,
        circuit_info,
        validation_angles[:, : circuit_info["n_qubits"]],
        theta,
        SHOTS,
        EVALUATION_SEED,
    )
    probabilities = _head_probabilities(features, head)
    predictions = probabilities.argmax(axis=1)
    metrics = _metrics(labels, probabilities)
    metrics["macro_precision"] = float(
        np.mean([item["precision"] for item in metrics["per_class"]])
    )
    metrics["macro_recall"] = float(
        np.mean([item["recall"] for item in metrics["per_class"]])
    )
    metrics["n_predicted_classes"] = int(np.unique(predictions).size)
    metrics["probability_true_class_mean"] = float(
        probabilities[np.arange(labels.size), labels].mean()
    )
    metrics["probability_prediction_mean"] = float(
        probabilities[np.arange(labels.size), predictions].mean()
    )
    rows = []
    for index, (truth, predicted, probs) in enumerate(
        zip(labels, predictions, probabilities)
    ):
        row = {
            "model_id": model_id,
            "validation_row": index,
            "example_id": f"val_{index:04d}",
            "true_label": int(truth),
            "predicted_label": int(predicted),
            "correct": bool(truth == predicted),
            "true_label_probability": float(probs[truth]),
            "prediction_confidence": float(probs[predicted]),
        }
        row.update(
            {f"probability_class_{class_id:02d}": float(probs[class_id])
             for class_id in LABELS}
        )
        rows.append(row)
    if len(rows) != 650 or probabilities.shape != (650, N_CLASSES):
        raise RuntimeError(f"{model_id}: unexpected validation prediction shape")
    return metrics, rows, features


def _save_checkpoint(
    directory: Path,
    state: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> None:
    if not directory.exists():
        directory.mkdir(parents=True)
    checkpoint_path = directory / "model_state.npz"
    manifest_path = directory / "checkpoint_manifest.json"
    if checkpoint_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint in {directory}")
    np.savez(checkpoint_path, **state)
    metadata["checkpoint_sha256"] = _sha256_file(checkpoint_path)
    metadata["component_sha256"] = {
        key: _array_sha256(value) for key, value in state.items()
    }
    _write_json(directory / "checkpoint_manifest.json", metadata)


def _bootstrap_balanced_accuracy_difference(
    labels: np.ndarray,
    model_predictions: np.ndarray,
    baseline_predictions: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    differences = np.zeros(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for class_id in LABELS:
        indices = np.flatnonzero(labels == class_id)
        sampled = rng.integers(0, len(indices), size=(BOOTSTRAP_REPLICATES, len(indices)))
        chosen = indices[sampled]
        differences += (
            (model_predictions[chosen] == labels[chosen]).mean(axis=1)
            - (baseline_predictions[chosen] == labels[chosen]).mean(axis=1)
        ) / N_CLASSES
    observed = float(
        np.mean(
            [
                (model_predictions[labels == class_id] == class_id).mean()
                - (baseline_predictions[labels == class_id] == class_id).mean()
                for class_id in LABELS
            ]
        )
    )
    low, high = np.quantile(differences, [0.025, 0.975])
    if not (low <= high and np.isfinite(differences).all()):
        raise RuntimeError("Invalid bootstrap interval")
    return {
        "observed_difference": observed,
        "ci_95_percentile": [float(low), float(high)],
        "bootstrap_std": float(differences.std(ddof=1)),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": seed,
        "method": "paired, class-stratified bootstrap over validation examples",
    }


def _write_partial_outputs(
    model_metrics: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    training_rows: list[dict[str, Any]],
) -> None:
    prediction_fields = [
        "model_id", "validation_row", "example_id", "true_label",
        "predicted_label", "correct", "true_label_probability",
        "prediction_confidence",
        *[f"probability_class_{class_id:02d}" for class_id in LABELS],
    ]
    _write_csv(
        OUTPUT_DIR / "QNIM_FAST_SCALING_METRICS.csv",
        model_metrics,
        list(model_metrics[0]) if model_metrics else ["model_id"],
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_FAST_SCALING_PREDICTIONS.csv",
        prediction_rows,
        prediction_fields,
    )
    _write_csv(
        OUTPUT_DIR / "QNIM_FAST_SCALING_TRAINING_LOGS.csv",
        training_rows,
        [
            "model_id", "step", "loss_plus", "loss_minus", "paired_loss",
            "update_norm", "theta_norm", "elapsed_seconds",
        ],
    )


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {OUTPUT_DIR}")

    X_train, y_train, X_validation, y_validation, dataset_manifest = (
        _load_train_and_validation()
    )
    frozen_state, q8_manifest, q8_curve = _load_frozen_q8()
    if q8_manifest["dataset"]["dataset_manifest_sha256"] != _sha256_file(
        DATASET_DIR / "dataset_manifest.json"
    ):
        raise ValueError("Frozen Q8 model refers to a different dataset manifest")
    if q8_manifest["dataset"]["train_file_sha256"] != {
        name: dataset_manifest["file_sha256"][name]
        for name in ("X_train_raw.npy", "y_train.npy")
    }:
        raise ValueError("Frozen Q8 model TRAIN hashes do not match current TRAIN")
    if q8_manifest["dataset"]["validation_file_sha256"] != {
        name: dataset_manifest["file_sha256"][name]
        for name in ("X_val_raw.npy", "y_val.npy")
    }:
        raise ValueError("Frozen Q8 model validation hashes do not match V2")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    (OUTPUT_DIR / "checkpoints").mkdir()
    print(
        "Preflight passed: 2600 TRAIN, 650 VALIDATION (50/class), "
        "frozen Q8-50 hashes valid; TEST not loaded; IBM not used.",
        flush=True,
    )

    all_metrics: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    all_training_logs: list[dict[str, Any]] = []
    all_features: dict[str, np.ndarray] = {}
    checkpoint_hashes: dict[str, str] = {}
    process = psutil.Process()

    # Evaluate the unmodified Q8-50 artifact on the complete fixed validation split.
    backend, q8_info = build_measurement_circuits(8)
    _, q8_validation_angles, q8_preprocessing, q8_preprocess_seconds, _ = (
        _prepare_inputs(8, X_train, X_validation, frozen_state)
    )
    q8_head = tuple(frozen_state[key] for key in ("W1", "b1", "W2", "b2"))
    q8_50_metrics, q8_50_predictions, q8_50_features = _predict(
        "Q8_50_frozen", backend, q8_info, q8_validation_angles, y_validation,
        frozen_state["theta"], q8_head,
    )
    all_metrics.append({
        "model_id": "Q8_50_frozen",
        "qubits": 8,
        "spsa_steps": 50,
        "seed": SEED,
        **{key: value for key, value in q8_50_metrics.items() if key != "confusion_matrix"
           and key != "per_class" and key != "prediction_counts"},
        "pca_seconds": q8_preprocess_seconds,
        "head_fit_seconds": 0.0,
        "spsa_seconds": 0.0,
        "wall_model_seconds": 0.0,
        "process_rss_mb_after_evaluation": process.memory_info().rss / 1024**2,
        "theta_l2_difference_from_frozen_at_step50": "",
        "explained_variance_ratio_sum": q8_manifest["pca"].get(
            "explained_variance_ratio_sum"
        ),
    })
    all_predictions.extend(q8_50_predictions)
    all_features["Q8_50_frozen"] = q8_50_features
    baseline_dir = OUTPUT_DIR / "checkpoints" / "Q8_50_frozen"
    baseline_dir.mkdir()
    shutil.copy2(
        Q8_SOURCE_DIR / q8_manifest["model_state_file"],
        baseline_dir / "model_state.npz",
    )
    baseline_checkpoint_hash = _sha256_file(baseline_dir / "model_state.npz")
    _write_json(
        baseline_dir / "checkpoint_manifest.json",
        {
            "model_id": "Q8_50_frozen",
            "source": str((Q8_SOURCE_DIR / q8_manifest["model_state_file"]).relative_to(ROOT)),
            "checkpoint_sha256": baseline_checkpoint_hash,
            "source_model_manifest_sha256": _sha256_file(
                Q8_SOURCE_DIR / "Q8_MODEL_MANIFEST.json"
            ),
            "frozen_original": True,
        },
    )
    checkpoint_hashes["Q8_50_frozen"] = baseline_checkpoint_hash
    all_training_logs.extend(
        {
            "model_id": "Q8_50_frozen",
            "step": row["step"],
            "loss_plus": row.get("loss_plus", ""),
            "loss_minus": row.get("loss_minus", ""),
            "paired_loss": (
                (row["loss_plus"] + row["loss_minus"]) / 2.0
                if "loss_plus" in row and "loss_minus" in row else ""
            ),
            "update_norm": row["update_norm"],
            "theta_norm": row.get("theta_norm", ""),
            "elapsed_seconds": "",
        }
        for row in q8_curve
    )
    _write_partial_outputs(all_metrics, all_predictions, all_training_logs)
    print(
        "Q8_50_frozen evaluated on all 650 validation examples: "
        f"accuracy={q8_50_metrics['accuracy']:.4f}, "
        f"balanced_accuracy={q8_50_metrics['balanced_accuracy']:.4f}",
        flush=True,
    )

    model_specs = [
        ("Q8_200", 8, 200),
        ("Q12_50", 12, 50),
        ("Q16_50", 16, 50),
    ]
    for model_id, n_qubits, steps in model_specs:
        model_started = time.perf_counter()
        backend, circuit_info = build_measurement_circuits(n_qubits)
        if n_qubits == 8:
            train_angles, validation_angles = _prepare_inputs(
                n_qubits, X_train, X_validation, frozen_state
            )[:2]
            transform_state = {
                key: frozen_state[key].copy()
                for key in ("pca_mean", "pca_components", "scaler_mean", "scaler_scale")
            }
            head = q8_head
            head_fit_seconds = 0.0
            readout_provenance = "reused unchanged from the frozen Q8-50 artifact"
        else:
            (
                train_angles,
                validation_angles,
                transform_state,
                pca_seconds,
                explained_variance,
            ) = _prepare_inputs(n_qubits, X_train, X_validation)
            head, head_fit_seconds = _fit_new_head(
                backend, circuit_info, train_angles, y_train
            )
            readout_provenance = (
                "new readout fitted only on 40 TRAIN examples per class"
            )

        model_dir = OUTPUT_DIR / "checkpoints" / model_id
        model_dir.mkdir()
        model_logs_path = model_dir / "training_log.csv"
        theta_difference_at_step_50: float | None = None

        def persist_progress(
            step: int, theta: np.ndarray, history: list[dict[str, Any]]
        ) -> None:
            nonlocal theta_difference_at_step_50
            _write_csv(
                model_logs_path,
                history,
                [
                    "model_id", "step", "loss_plus", "loss_minus", "paired_loss",
                    "update_norm", "theta_norm", "elapsed_seconds",
                ],
            )
            if model_id == "Q8_200" and step == 50:
                theta_difference_at_step_50 = float(
                    np.linalg.norm(theta - frozen_state["theta"])
                )
            if step % 50 == 0 or step == steps:
                np.savez(model_dir / f"theta_step_{step:03d}.npz", theta=theta)

        theta, history, spsa_seconds = _train_theta(
            model_id,
            backend,
            circuit_info,
            train_angles,
            y_train,
            head,
            steps,
            persist_progress,
        )
        if n_qubits == 8:
            pca_seconds = 0.0
            explained_variance = q8_manifest["pca"].get(
                "explained_variance_ratio_sum"
            )
        W1, b1, W2, b2 = head
        checkpoint_state = {
            **transform_state,
            "theta": np.asarray(theta, dtype=np.float64),
            "W1": np.asarray(W1, dtype=np.float64),
            "b1": np.asarray(b1, dtype=np.float64),
            "W2": np.asarray(W2, dtype=np.float64),
            "b2": np.asarray(b2, dtype=np.float64),
        }
        checkpoint_metadata = {
            "model_id": model_id,
            "qubits": n_qubits,
            "pca_components": n_qubits,
            "pca_fit_split": "TRAIN only",
            "scaler_fit_split": "TRAIN only",
            "seed": SEED,
            "spsa_steps": steps,
            "shots": SHOTS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "readout_hidden_size": circuit_info["hidden_size"],
            "readout_provenance": readout_provenance,
            "q8_theta_l2_difference_from_frozen_at_step_50": (
                theta_difference_at_step_50 if n_qubits == 8 else None
            ),
            "dataset_manifest_sha256": _sha256_file(
                DATASET_DIR / "dataset_manifest.json"
            ),
            "test_accessed": False,
            "ibm_jobs_submitted": False,
        }
        _save_checkpoint(model_dir, checkpoint_state, checkpoint_metadata)
        checkpoint_hashes[model_id] = _sha256_file(model_dir / "model_state.npz")

        predictions_metrics, prediction_rows, features = _predict(
            model_id,
            backend,
            circuit_info,
            validation_angles,
            y_validation,
            theta,
            head,
        )
        all_features[model_id] = features
        all_predictions.extend(prediction_rows)
        all_training_logs.extend(history)
        all_metrics.append({
            "model_id": model_id,
            "qubits": n_qubits,
            "spsa_steps": steps,
            "seed": SEED,
            **{key: value for key, value in predictions_metrics.items()
               if key != "confusion_matrix" and key != "per_class"
               and key != "prediction_counts"},
            "pca_seconds": pca_seconds,
            "head_fit_seconds": head_fit_seconds,
            "spsa_seconds": spsa_seconds,
            "wall_model_seconds": time.perf_counter() - model_started,
            "process_rss_mb_after_evaluation": process.memory_info().rss / 1024**2,
            "theta_l2_difference_from_frozen_at_step50": (
                theta_difference_at_step_50 if n_qubits == 8 else ""
            ),
            "explained_variance_ratio_sum": explained_variance,
        })
        _write_partial_outputs(all_metrics, all_predictions, all_training_logs)
        print(
            f"{model_id} completed on all 650 validation examples: "
            f"accuracy={predictions_metrics['accuracy']:.4f}, "
            f"balanced_accuracy={predictions_metrics['balanced_accuracy']:.4f}, "
            f"macro_f1={predictions_metrics['macro_f1']:.4f}, "
            f"spsa_time={all_metrics[-1]['spsa_seconds']:.1f}s",
            flush=True,
        )

    prediction_by_model = {
        model_id: np.asarray(
            [row["predicted_label"] for row in all_predictions if row["model_id"] == model_id],
            dtype=np.int64,
        )
        for model_id, _, _ in [("Q8_50_frozen", 8, 50), *model_specs]
    }
    baseline_predictions = prediction_by_model["Q8_50_frozen"]
    comparisons: dict[str, Any] = {}
    for offset, model_id in enumerate(("Q8_200", "Q12_50", "Q16_50")):
        model_predictions = prediction_by_model[model_id]
        comparisons[model_id] = {
            "paired_bootstrap_balanced_accuracy_difference_vs_Q8_50": (
                _bootstrap_balanced_accuracy_difference(
                    y_validation, model_predictions, baseline_predictions, SEED + offset
                )
            ),
            "correct_to_incorrect": int(
                np.sum(
                    (baseline_predictions == y_validation)
                    & (model_predictions != y_validation)
                )
            ),
            "incorrect_to_correct": int(
                np.sum(
                    (baseline_predictions != y_validation)
                    & (model_predictions == y_validation)
                )
            ),
            "prediction_disagreements": int(
                np.sum(model_predictions != baseline_predictions)
            ),
        }

    confusion_rows = []
    per_model_details = {}
    for row in all_metrics:
        model_id = row["model_id"]
        model_rows = [item for item in all_predictions if item["model_id"] == model_id]
        predictions = np.asarray([item["predicted_label"] for item in model_rows])
        matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
        np.add.at(matrix, (y_validation, predictions), 1)
        for true_class in LABELS:
            confusion_rows.append(
                {
                    "model_id": model_id,
                    "true_label": int(true_class),
                    **{
                        f"predicted_{predicted_class}": int(
                            matrix[true_class, predicted_class]
                        )
                        for predicted_class in LABELS
                    },
                }
            )
        per_model_details[model_id] = {
            **row,
            "confusion_matrix": matrix.tolist(),
            "prediction_counts": np.bincount(
                predictions, minlength=N_CLASSES
            ).astype(int).tolist(),
            "per_class": _metrics(
                y_validation,
                np.asarray(
                    [
                        [item[f"probability_class_{class_id:02d}"] for class_id in LABELS]
                        for item in model_rows
                    ],
                    dtype=np.float64,
                ),
            )["per_class"],
        }

    confusion_fields = [
        "model_id", "true_label", *[f"predicted_{i}" for i in LABELS]
    ]
    _write_csv(
        OUTPUT_DIR / "QNIM_FAST_SCALING_CONFUSION_MATRIX.csv",
        confusion_rows,
        confusion_fields,
    )
    _write_json(
        OUTPUT_DIR / "QNIM_FAST_SCALING_STATISTICS.json",
        {
            "study_type": "exploratory local Aer/MPS screening",
            "models": per_model_details,
            "paired_comparisons_vs_Q8_50": comparisons,
            "uniform_chance_accuracy": 1.0 / N_CLASSES,
            "bootstrap": {
                "replicates": BOOTSTRAP_REPLICATES,
                "seed": SEED,
                "confidence_level": 0.95,
                "method": "paired, class-stratified percentile bootstrap",
                "test_accessed": False,
            },
            "interpretation_limits": [
                "The V2 validation set has been used in prior exploratory work.",
                "One fixed training seed does not estimate variability across training seeds.",
                "No independent test set was accessed.",
                "This experiment uses Aer/MPS simulations only; it is not hardware evidence.",
                "No quantum advantage or generalization claim is supported.",
            ],
        },
    )

    balanced_accuracy = {
        model["model_id"]: model["balanced_accuracy"] for model in all_metrics
    }
    q8_extended_delta = comparisons["Q8_200"][
        "paired_bootstrap_balanced_accuracy_difference_vs_Q8_50"
    ]["observed_difference"]
    q12_delta = comparisons["Q12_50"][
        "paired_bootstrap_balanced_accuracy_difference_vs_Q8_50"
    ]["observed_difference"]
    q16_delta = comparisons["Q16_50"][
        "paired_bootstrap_balanced_accuracy_difference_vs_Q8_50"
    ]["observed_difference"]
    qubit_trend = (
        "observed balanced accuracy rises monotonically from Q8 to Q12 to Q16"
        if balanced_accuracy["Q8_50_frozen"] <= balanced_accuracy["Q12_50"]
        <= balanced_accuracy["Q16_50"]
        else "observed balanced accuracy does not rise monotonically from Q8 to Q12 to Q16"
    )
    report_lines = [
        "# QNIM fast local scaling screening",
        "",
        "**Status: exploratory local Aer/MPS experiment; no IBM Runtime, Sampler, or QPU was used.**",
        "",
        "## Protocol",
        "",
        f"- Dataset: `{dataset_manifest['dataset_id']}`; TRAIN 2,600 (200/class), VALIDATION 650 (50/class).",
        "- TEST was not loaded or accessed. Validation was used only for evaluation, without early stopping or model selection.",
        "- Seed 42; 128 shots/circuit; three readout bases (Z, X, Y); batch size 16; SPSA learning rate 0.01.",
        "- Q8-50 is the original frozen checkpoint. Q8-200 starts from the same seed-42 theta initialization and reuses the unchanged Q8-50 PCA, scaler, and readout.",
        "- Q12/Q16 use randomized PCA with 12/16 components, TRAIN-only StandardScaler, the same 3-layer re-uploading ansatz, and a readout fitted on 40 TRAIN examples/class.",
        "- No early stopping; each new model retained its final theta at the requested step count. Intermediate theta snapshots and per-step logs were saved in each new checkpoint directory.",
        "- Aer/MPS validation measurements use a common fixed simulator seed and all 650 validation examples.",
        "",
        "## Results",
        "",
        "| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Predicted classes | Cross-entropy | SPSA time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in all_metrics:
        report_lines.append(
            f"| {model['model_id']} | {model['accuracy']:.4f} | "
            f"{model['balanced_accuracy']:.4f} | {model['macro_precision']:.4f} | "
            f"{model['macro_recall']:.4f} | {model['macro_f1']:.4f} | "
            f"{model['n_predicted_classes']} | {model['cross_entropy']:.4f} | "
            f"{model['spsa_seconds']:.1f} |"
        )
    report_lines += [
        "",
        "Chance accuracy for 13 balanced classes is 7.69%; observed accuracy alone is not evidence of generalization.",
        "",
        "## Paired comparisons to frozen Q8-50",
        "",
        "| Model | Balanced-accuracy difference | Stratified paired bootstrap 95% CI | Correct→wrong | Wrong→correct | Prediction disagreements |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model_id, comparison in comparisons.items():
        bootstrap = comparison["paired_bootstrap_balanced_accuracy_difference_vs_Q8_50"]
        low, high = bootstrap["ci_95_percentile"]
        report_lines.append(
            f"| {model_id} | {bootstrap['observed_difference']:+.4f} | "
            f"[{low:+.4f}, {high:+.4f}] | "
            f"{comparison['correct_to_incorrect']} | {comparison['incorrect_to_correct']} | "
            f"{comparison['prediction_disagreements']} |"
        )
    report_lines += [
        "",
        "Intervals are paired, class-stratified percentile bootstrap intervals over the fixed validation examples (10,000 replicates). They quantify example-sampling uncertainty conditional on these fitted models; they do not capture training-seed variability.",
        "",
        "## Interpretation",
        "",
        "- The comparisons are exploratory because this validation set has been used in earlier exploratory studies.",
        "- One seed per newly trained condition is insufficient to estimate training variability.",
        "- Process RSS values are snapshots after evaluation, not peak-memory measurements.",
        "- Q12/Q16 change the PCA dimension, circuit input dimension, feature count, and readout capacity alongside qubit count; the comparison is a controlled protocol screen, not an isolated causal effect of qubit count.",
        "- Q8-200 versus Q8-50 isolates the SPSA budget more directly, but the result remains conditional on this dataset, seed, simulator, and frozen readout.",
        f"- A. Q8-200 vs Q8-50: observed balanced-accuracy change {q8_extended_delta:+.4f}; paired-bootstrap 95% CI is shown above.",
        f"- B. Q12-50 vs Q8-50: observed balanced-accuracy change {q12_delta:+.4f}; paired-bootstrap 95% CI is shown above.",
        f"- C. Q16-50 vs Q8-50: observed balanced-accuracy change {q16_delta:+.4f}; paired-bootstrap 95% CI is shown above.",
        f"- D. Qubit-count pattern: {qubit_trend}; one seed and architecture-dependent readouts preclude a general scaling claim.",
        f"- E. Q8-200 used {all_metrics[1]['spsa_seconds']:.1f}s of SPSA for a {q8_extended_delta:+.4f} balanced-accuracy change; Q12-50 and Q16-50 used {all_metrics[2]['spsa_seconds']:.1f}s and {all_metrics[3]['spsa_seconds']:.1f}s for changes of {q12_delta:+.4f} and {q16_delta:+.4f}. These are descriptive comparisons, not evidence that either resource change is generally superior.",
        "- No independent generalization, physical hardware performance, or quantum advantage is established.",
        "",
        "## Files and integrity",
        "",
        "- `QNIM_FAST_SCALING_METRICS.csv`: aggregate metrics.",
        "- `QNIM_FAST_SCALING_PREDICTIONS.csv`: per-example labels and 13-class probabilities.",
        "- `QNIM_FAST_SCALING_CONFUSION_MATRIX.csv`: 13×13 confusion matrix per model.",
        "- `QNIM_FAST_SCALING_STATISTICS.json`: metrics, paired comparisons, bootstrap intervals, and limits.",
        "- `QNIM_FAST_SCALING_TRAINING_LOGS.csv`: original frozen Q8-50 curve and new SPSA step logs.",
        "- `checkpoints/`: frozen Q8-50 copy and independent new-model checkpoints.",
        "",
    ]
    (OUTPUT_DIR / "QNIM_FAST_SCALING_REPORT.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    files_for_hash = [
        path for path in OUTPUT_DIR.rglob("*")
        if path.is_file() and path.name != "QNIM_FAST_SCALING_INTEGRITY.json"
    ]
    integrity = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_directory": str(OUTPUT_DIR.relative_to(ROOT)),
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_manifest_sha256": _sha256_file(
            DATASET_DIR / "dataset_manifest.json"
        ),
        "dataset_file_sha256": {
            name: dataset_manifest["file_sha256"][name]
            for name in ("X_train_raw.npy", "y_train.npy", "X_val_raw.npy", "y_val.npy")
        },
        "frozen_q8_model_manifest_sha256": _sha256_file(
            Q8_SOURCE_DIR / "Q8_MODEL_MANIFEST.json"
        ),
        "frozen_q8_state_sha256": q8_manifest["model_state_sha256"],
        "frozen_q8_training_curve_sha256": _sha256_file(
            Q8_SOURCE_DIR / "q8_training_curve.json"
        ),
        "new_checkpoint_sha256": checkpoint_hashes,
        "features_sha256": {
            model_id: _array_sha256(features)
            for model_id, features in all_features.items()
        },
        "result_file_sha256": {
            str(path.relative_to(OUTPUT_DIR)): _sha256_file(path)
            for path in files_for_hash
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "seed": SEED,
        "shots_per_circuit": SHOTS,
        "test_accessed": False,
        "ibm_runtime_initialized": False,
        "sampler_initialized": False,
        "qpu_jobs_submitted": False,
    }
    _write_json(OUTPUT_DIR / "QNIM_FAST_SCALING_INTEGRITY.json", integrity)
    print(f"All requested local conditions completed. Results: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
