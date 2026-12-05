"""Train and freeze a reproducible Q8 hardware candidate using TRAIN only."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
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


DATASET_DIR = ROOT / "results" / "scaling_study" / "qnim_q1_6_dataset_v2_pca64"
OUTPUT_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "q8_first_hardware"
)
MODEL_ID = "QNIM_Q8_HW_V1"
SEED = 42
SHOTS = 128
STEPS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.01
VALIDATION_SELECTION_SEED = 20261127


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_train_and_validation() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]
]:
    manifest_path = DATASET_DIR / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != "QNIM_Q1_6_DATASET_V2_PCA64":
        raise ValueError("Unexpected QNIM V2 dataset identifier")
    if manifest.get("status") != "immutable_complete":
        raise ValueError("QNIM V2 source dataset is not immutable_complete")

    arrays = {}
    hashes = manifest.get("file_sha256", {})
    for filename in ("X_train_raw.npy", "y_train.npy", "X_val_raw.npy", "y_val.npy"):
        path = DATASET_DIR / filename
        expected = hashes.get(filename)
        if expected is None or _sha256_file(path) != expected:
            raise ValueError(f"Dataset integrity check failed for {filename}")
        arrays[filename] = np.load(path, allow_pickle=False)

    X_train = arrays["X_train_raw.npy"]
    y_train = arrays["y_train.npy"]
    X_validation = arrays["X_val_raw.npy"]
    y_validation = arrays["y_val.npy"]
    if X_train.shape != (2600, 16384) or y_train.shape != (2600,):
        raise ValueError("Unexpected TRAIN shape")
    if X_validation.shape != (650, 16384) or y_validation.shape != (650,):
        raise ValueError("Unexpected validation shape")
    if not np.isfinite(X_train).all() or not np.isfinite(X_validation).all():
        raise ValueError("TRAIN or validation contains non-finite values")
    if not np.array_equal(np.bincount(y_train, minlength=N_CLASSES), [200] * N_CLASSES):
        raise ValueError("TRAIN must contain 200 examples per class")
    if not np.array_equal(
        np.bincount(y_validation, minlength=N_CLASSES), [50] * N_CLASSES
    ):
        raise ValueError("Validation must contain 50 examples per class")
    return (
        X_train,
        y_train.astype(np.int64, copy=False),
        X_validation,
        y_validation.astype(np.int64, copy=False),
        manifest,
    )


def _select_validation_rows(labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(VALIDATION_SELECTION_SEED)
    selected = [
        rng.choice(np.flatnonzero(labels == class_id), 5, replace=False)
        for class_id in range(N_CLASSES)
    ]
    indices = np.sort(np.concatenate(selected)).astype(np.int64)
    if not np.array_equal(
        np.bincount(labels[indices], minlength=N_CLASSES), [5] * N_CLASSES
    ):
        raise RuntimeError("Validation sample is not stratified at five per class")
    return indices


def _transform(
    X: np.ndarray,
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pca_scores = (X - pca_mean) @ pca_components.T
    scaled = (pca_scores - scaler_mean) / scaler_scale
    angles = np.pi * np.tanh(scaled / 2.0)
    if not np.isfinite(angles).all():
        raise ValueError("Preprocessing produced non-finite circuit inputs")
    return scaled, angles


def train_and_freeze(output_directory: Path = OUTPUT_DIR) -> Path:
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite {output_directory}")

    X_train, y_train, X_validation, y_validation, dataset_manifest = (
        _load_train_and_validation()
    )
    pca = PCA(n_components=8, svd_solver="randomized", random_state=SEED)
    train_pca = pca.fit_transform(X_train)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_pca)
    train_angles = np.pi * np.tanh(train_scaled / 2.0)

    validation_indices = _select_validation_rows(y_validation)
    validation_scaled, validation_angles = _transform(
        X_validation[validation_indices],
        pca.mean_,
        pca.components_,
        scaler.mean_,
        scaler.scale_,
    )

    simulator, circuit_info = build_measurement_circuits(8)
    if circuit_info["n_qubits"] != 8 or circuit_info["readout_features"] != 45:
        raise RuntimeError("Unexpected Q8 circuit or readout dimensions")
    if circuit_info["hidden_size"] != 6 or circuit_info["n_quantum_parameters"] != 48:
        raise RuntimeError("Unexpected Q8 parameterization")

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
    theta = np.random.default_rng(SEED + 1000).normal(
        0.0, 0.05, circuit_info["n_quantum_parameters"]
    )
    head_features = _simulate_readout(
        simulator,
        circuit_info,
        train_angles[head_indices, :8],
        theta,
        SHOTS,
        SEED + 80000,
    )
    head = _fit_head(
        head_features,
        y_train[head_indices],
        circuit_info["hidden_size"],
        SEED + 90000,
    )

    rng = np.random.default_rng(SEED + 50000)
    simulator_seed = SEED + 100000
    training_curve = []

    def evaluate(indices: np.ndarray, parameters: np.ndarray, call_seed: int) -> float:
        features = _simulate_readout(
            simulator,
            circuit_info,
            train_angles[indices, :8],
            parameters,
            SHOTS,
            call_seed,
        )
        probabilities = _head_probabilities(features, head)
        return float(
            -np.log(
                np.clip(
                    probabilities[np.arange(len(indices)), y_train[indices]],
                    1e-12,
                    1.0,
                )
            ).mean()
        )

    for step in range(1, STEPS + 1):
        indices = rng.choice(len(y_train), BATCH_SIZE, replace=False)
        delta = rng.choice(np.array([-1.0, 1.0]), theta.size)
        c_k = 0.1 / step**0.101
        a_k = LEARNING_RATE / step**0.602
        loss_plus = evaluate(indices, theta + c_k * delta, simulator_seed)
        loss_minus = evaluate(indices, theta - c_k * delta, simulator_seed + 1000)
        update = -a_k * ((loss_plus - loss_minus) / (2.0 * c_k)) * delta
        theta += update
        training_curve.append(
            {
                "step": step,
                "loss_plus": loss_plus,
                "loss_minus": loss_minus,
                "update_norm": float(np.linalg.norm(update)),
                "theta_norm": float(np.linalg.norm(theta)),
            }
        )
        simulator_seed += 2000

    validation_features = _simulate_readout(
        simulator,
        circuit_info,
        validation_angles[:, :8],
        theta,
        SHOTS,
        simulator_seed + 1,
    )
    probabilities = _head_probabilities(validation_features, head)
    metrics = _metrics(y_validation[validation_indices], probabilities)

    W1, b1, W2, b2 = head
    state = {
        "pca_mean": np.asarray(pca.mean_, dtype=np.float64),
        "pca_components": np.asarray(pca.components_, dtype=np.float64),
        "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64),
        "theta": np.asarray(theta, dtype=np.float64),
        "W1": np.asarray(W1, dtype=np.float64),
        "b1": np.asarray(b1, dtype=np.float64),
        "W2": np.asarray(W2, dtype=np.float64),
        "b2": np.asarray(b2, dtype=np.float64),
    }
    component_hashes = {
        name: _array_sha256(value) for name, value in state.items()
    }

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    output_directory.mkdir(parents=False, exist_ok=False)
    state_path = output_directory / "q8_model_state.npz"
    with state_path.open("wb") as stream:
        np.savez(stream, **state)
    _write_json(output_directory / "q8_training_curve.json", training_curve)
    local_result = {
        "result_type": "local_Aer_MPS_simulation_not_QPU",
        "shots_per_circuit": SHOTS,
        "validation_selection_seed": VALIDATION_SELECTION_SEED,
        "validation_indices": validation_indices.tolist(),
        "validation_labels": y_validation[validation_indices].tolist(),
        "validation_metrics": metrics,
        "predicted_labels": probabilities.argmax(axis=1).astype(int).tolist(),
        "features_sha256": _array_sha256(validation_features),
        "validation_scaled_sha256": _array_sha256(validation_scaled),
        "validation_angles_sha256": _array_sha256(validation_angles),
    }
    _write_json(output_directory / "q8_local_validation.json", local_result)

    with np.load(state_path, allow_pickle=False) as saved:
        restored = {name: saved[name] for name in state}
    restored_scaled, restored_angles = _transform(
        X_validation[validation_indices],
        restored["pca_mean"],
        restored["pca_components"],
        restored["scaler_mean"],
        restored["scaler_scale"],
    )
    restored_head = tuple(
        restored[name] for name in ("W1", "b1", "W2", "b2")
    )
    restored_probabilities = _head_probabilities(validation_features, restored_head)
    if not np.array_equal(restored_angles, validation_angles):
        raise RuntimeError("Saved preprocessing did not reproduce validation inputs")
    if not np.array_equal(restored_scaled, validation_scaled):
        raise RuntimeError("Saved scaler did not reproduce validation values")
    if not np.array_equal(restored_probabilities, probabilities):
        raise RuntimeError("Saved readout did not reproduce validation probabilities")
    if not np.array_equal(restored["theta"], theta):
        raise RuntimeError("Saved theta differs from the frozen parameters")

    configuration = {
        "model_id": MODEL_ID,
        "model_status": "frozen_new_variant_local_simulator_training",
        "historical_q8_v2_reproduction": False,
        "seed": SEED,
        "classes": N_CLASSES,
        "logical_qubits": 8,
        "pca": {
            "n_components": 8,
            "solver": "randomized",
            "random_state": SEED,
            "fit_rows": int(len(y_train)),
            "fit_split": "TRAIN only",
        },
        "standard_scaler": {
            "fit_rows": int(len(y_train)),
            "fit_split": "TRAIN only",
            "with_mean": True,
            "with_std": True,
        },
        "input_map": "pi * tanh(StandardScaler(PCA_train_only) / 2)",
        "circuit": {
            "architecture": "3-layer local angle data re-uploading",
            "encoding": "RY(x_q), RZ(x_q) per qubit per layer",
            "trainable_gates": "RY(theta), RZ(theta) per qubit per layer",
            "entanglement": "linear nearest-neighbor CX in even/odd edge sweeps",
            "theta_count": 48,
            "logical_depth_before_basis_change": 18,
        },
        "readout": {
            "bases_in_order": ["Z", "X", "Y"],
            "features_per_basis": 15,
            "feature_order_per_basis": [
                "single-qubit expectations q0..q7",
                "adjacent-pair expectations (q0,q1)..(q6,q7)",
            ],
            "total_features": 45,
            "head": "ReLU MLP, input=45, hidden=6, output=13",
            "head_parameter_count": int(sum(value.size for value in head)),
        },
        "training": {
            "engine": "Qiskit Aer matrix_product_state",
            "simulator_only": True,
            "optimizer": "SPSA on theta; MLP fit once before theta optimization",
            "steps": STEPS,
            "batch_size": BATCH_SIZE,
            "shots": SHOTS,
            "learning_rate": LEARNING_RATE,
            "perturbation": "0.1 / step**0.101",
            "learning_rate_schedule": "learning_rate / step**0.602",
            "head_fit_examples_per_class": 40,
            "head_fit_iterations": 1500,
            "head_learning_rate": 0.3,
            "head_l2": 1e-4,
            "head_momentum": 0.9,
        },
        "validation": {
            "source_split": "V2 validation only; never used for fit",
            "rows": int(len(validation_indices)),
            "examples_per_class": 5,
            "selection_seed": VALIDATION_SELECTION_SEED,
            "indices_sha256": _array_sha256(validation_indices),
        },
        "dataset": {
            "dataset_id": dataset_manifest["dataset_id"],
            "dataset_manifest_sha256": _sha256_file(
                DATASET_DIR / "dataset_manifest.json"
            ),
            "train_file_sha256": {
                name: dataset_manifest["file_sha256"][name]
                for name in ("X_train_raw.npy", "y_train.npy")
            },
            "validation_file_sha256": {
                name: dataset_manifest["file_sha256"][name]
                for name in ("X_val_raw.npy", "y_val.npy")
            },
            "test_accessed": False,
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "local_simulation": {
            "circuit_executions": (
                40 * N_CLASSES * 3
                + 2 * STEPS * BATCH_SIZE * 3
                + len(validation_indices) * 3
            ),
            "shots": (
                40 * N_CLASSES * 3
                + 2 * STEPS * BATCH_SIZE * 3
                + len(validation_indices) * 3
            )
            * SHOTS,
            "qpu_jobs_submitted": False,
        },
    }
    model_manifest = {
        **configuration,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_state_file": state_path.name,
        "model_state_sha256": _sha256_file(state_path),
        "component_sha256": component_hashes,
        "round_trip_validation": "passed",
        "frozen": True,
    }
    _write_json(output_directory / "Q8_MODEL_MANIFEST.json", model_manifest)
    return output_directory


if __name__ == "__main__":
    result_path = train_and_freeze()
    print(f"Frozen {MODEL_ID} at {result_path}")
