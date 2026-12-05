"""Re-uploading QNIM scale study. Defaults to a compile-only cost preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infrastructure.qiskit_vqc_trainer import _fit_readout_mlp_classically

DATASET_DIR = ROOT / "results" / "scaling_study" / "qnim_q1_6_dataset_v2_pca64"
OUTPUT_ROOT = ROOT / "results" / "scaling_study" / "qnim_aer_scaling_study_v2"
N_CLASSES = 13
SCALE_SIZES = (8, 12, 16, 20, 24, 32)
REUPLOAD_LAYERS = 3
READOUT_BASES = ("Z", "X", "Y")
HEAD_SIZES = {8: 6, 12: 4, 16: 3, 20: 3, 24: 2, 32: 2}

PROFILES = {
    "screen": {
        "seeds": (42, 43, 44),
        "steps": 50,
        "shots": 128,
        "batch_size": 16,
        "learning_rate": 0.01,
    },
    "full": {
        "seeds": (42, 43, 44, 45, 46),
        "steps": 200,
        "shots": 256,
        "batch_size": 32,
        "learning_rate": 0.01,
    },
}


def readout_feature_count(n_qubits: int) -> int:
    return 6 * n_qubits - 3


def hidden_size_for_qubits(n_qubits: int) -> int:
    if not isinstance(n_qubits, int) or not 8 <= n_qubits <= 32:
        raise ValueError("Readout scaling supports integer registers from 8 to 32")
    # Extends the existing grid's exact ceil(48 / n) width rule to intermediate sizes.
    return (48 + n_qubits - 1) // n_qubits


def mlp_parameter_count(n_features: int, n_classes: int, hidden_size: int) -> int:
    return hidden_size * (n_features + 1) + n_classes * (hidden_size + 1)


def estimate_profile(profile: str) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    settings = PROFILES[profile]
    model_seed_pairs = len(SCALE_SIZES) * len(settings["seeds"])
    training_circuits = (
        model_seed_pairs
        * 2
        * settings["steps"]
        * settings["batch_size"]
        * len(READOUT_BASES)
    )
    warm_start_and_validation = (
        model_seed_pairs * 2 * 40 * N_CLASSES * len(READOUT_BASES)
    )
    total_circuits = training_circuits + warm_start_and_validation
    pubs = model_seed_pairs * (
        2 * settings["steps"] * len(READOUT_BASES)
        + 2 * len(READOUT_BASES)
    )
    return {
        "profile": profile,
        **settings,
        "model_count": len(SCALE_SIZES),
        "model_seed_pairs": model_seed_pairs,
        "readout_bases_per_example": len(READOUT_BASES),
        "training_circuit_executions": training_circuits,
        "warm_start_and_validation_circuit_executions": warm_start_and_validation,
        "total_local_circuit_executions": total_circuits,
        "total_simulated_shots": total_circuits * settings["shots"],
        "logical_pubs_if_batched_by_basis": pubs,
        "estimated_jobs_if_synchronized_by_step": (
            settings["steps"] + 2 * len(READOUT_BASES)
        ),
        "estimated_jobs_if_separate_per_model_seed_step": (
            model_seed_pairs * (settings["steps"] + 2)
        ),
        "job_estimate_note": (
            "Packaging estimate only; IBM job limits and PUB payloads are not checked."
        ),
    }


def build_reupload_circuit(n_qubits: int):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    if not isinstance(n_qubits, int) or not 8 <= n_qubits <= 32:
        raise ValueError(f"Unsupported register size: {n_qubits}")
    inputs = ParameterVector("x", n_qubits)
    weights = ParameterVector("theta", 2 * n_qubits * REUPLOAD_LAYERS)
    circuit = QuantumCircuit(n_qubits)
    weight_index = 0
    for _ in range(REUPLOAD_LAYERS):
        for qubit in range(n_qubits):
            circuit.ry(inputs[qubit], qubit)
            circuit.rz(inputs[qubit], qubit)
        for qubit in range(n_qubits):
            circuit.ry(weights[weight_index], qubit)
            circuit.rz(weights[weight_index + 1], qubit)
            weight_index += 2
        for start in (0, 1):
            for left in range(start, n_qubits - 1, 2):
                circuit.cx(left, left + 1)
    return circuit, list(inputs), list(weights)


def build_measurement_circuits(n_qubits: int):
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    state_circuit, inputs, weights = build_reupload_circuit(n_qubits)
    backend = AerSimulator(method="matrix_product_state")
    compiled = {}
    for basis in READOUT_BASES:
        measured = state_circuit.copy()
        if basis == "X":
            for qubit in range(n_qubits):
                measured.h(qubit)
        elif basis == "Y":
            for qubit in range(n_qubits):
                measured.sdg(qubit)
                measured.h(qubit)
        measured.measure_all()
        compiled[basis] = transpile(
            measured,
            backend=backend,
            initial_layout=list(range(n_qubits)),
            optimization_level=1,
            seed_transpiler=42,
        )
        if compiled[basis].num_parameters != n_qubits + 2 * n_qubits * REUPLOAD_LAYERS:
            raise RuntimeError(f"Unexpected parameter count in {basis}-basis circuit")
    operations = {
        key: int(value)
        for key, value in compiled["Z"].count_ops().items()
    }
    return backend, {
        "n_qubits": n_qubits,
        "n_features": n_qubits,
        "input_parameters": inputs,
        "quantum_parameters": weights,
        "circuits": compiled,
        "n_quantum_parameters": len(weights),
        "readout_features": readout_feature_count(n_qubits),
        "hidden_size": hidden_size_for_qubits(n_qubits),
        "mlp_parameters": mlp_parameter_count(
            readout_feature_count(n_qubits),
            N_CLASSES,
            hidden_size_for_qubits(n_qubits),
        ),
        "total_trainable_parameters": len(weights)
        + mlp_parameter_count(
            readout_feature_count(n_qubits),
            N_CLASSES,
            hidden_size_for_qubits(n_qubits),
        ),
        "state_preparation_depth": int(state_circuit.depth()),
        "measurement_depth_by_basis": {
            basis: int(circuit.depth()) for basis, circuit in compiled.items()
        },
        "gate_counts": operations,
    }


def _pauli_features(counts: dict[str, int], n_qubits: int) -> np.ndarray:
    total = sum(counts.values())
    if total < 1:
        raise ValueError("Counts must contain at least one shot")
    single = np.zeros(n_qubits, dtype=np.float64)
    neighbors = np.zeros(n_qubits - 1, dtype=np.float64)
    for bitstring, count in counts.items():
        bits = bitstring[-n_qubits:].rjust(n_qubits, "0")
        values = np.fromiter(
            (1.0 - 2.0 * int(bits[-(q + 1)]) for q in range(n_qubits)),
            dtype=np.float64,
            count=n_qubits,
        )
        single += count * values
        neighbors += count * values[:-1] * values[1:]
    return np.concatenate((single, neighbors)) / total


def counts_to_readout(
    counts_by_basis: dict[str, dict[str, int]], n_qubits: int
) -> np.ndarray:
    if tuple(counts_by_basis) != READOUT_BASES:
        raise ValueError(f"Counts must be ordered as {READOUT_BASES}")
    return np.concatenate(
        [_pauli_features(counts_by_basis[basis], n_qubits) for basis in READOUT_BASES]
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_train_only() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    manifest_path = DATASET_DIR / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "immutable_complete":
        raise ValueError("TRAIN source dataset is not marked immutable_complete")
    arrays = {}
    hashes = {}
    for filename in ("X_train_raw.npy", "y_train.npy"):
        expected = manifest.get("file_sha256", {}).get(filename)
        path = DATASET_DIR / filename
        if expected is None or _sha256_file(path) != expected:
            raise ValueError(f"TRAIN integrity check failed for {filename}")
        hashes[filename] = expected
        arrays[filename] = np.load(path, allow_pickle=False)
    X = arrays["X_train_raw.npy"]
    y = arrays["y_train.npy"]
    if X.shape != (2600, 16384) or y.shape != (2600,):
        raise ValueError(f"Unexpected TRAIN shapes: X={X.shape}, y={y.shape}")
    if not np.isfinite(X).all() or not np.array_equal(
        np.unique(y), np.arange(N_CLASSES)
    ):
        raise ValueError("TRAIN contains non-finite features or invalid labels")
    if not np.all(np.bincount(y, minlength=N_CLASSES) == 200):
        raise ValueError("TRAIN must contain 200 examples per class")
    return X, y.astype(np.int64, copy=False), {
        "dataset_id": manifest["dataset_id"],
        "dataset_manifest_sha256": _sha256_file(manifest_path),
        "train_file_sha256": hashes,
        "train_shape": list(X.shape),
        "test_accessed": False,
        "ibm_jobs_submitted": False,
        "source_group_ids_available": False,
    }


def _prepare_split(
    X: np.ndarray, y: np.ndarray, seed: int
) -> dict[str, Any]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    train_indices, validation_indices = next(
        splitter.split(np.zeros(y.size), y)
    )
    pca = PCA(n_components=max(SCALE_SIZES), svd_solver="randomized", random_state=seed)
    train_pca = pca.fit_transform(X[train_indices])
    validation_pca = pca.transform(X[validation_indices])
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_pca)
    validation_scaled = scaler.transform(validation_pca)
    train_angles = np.pi * np.tanh(train_scaled / 2.0)
    validation_angles = np.pi * np.tanh(validation_scaled / 2.0)
    train_labels = y[train_indices]
    head_indices = np.concatenate(
        [
            np.random.default_rng(seed + class_id).choice(
                np.flatnonzero(train_labels == class_id), 40, replace=False
            )
            for class_id in range(N_CLASSES)
        ]
    )
    return {
        "train_angles": train_angles,
        "validation_angles": validation_angles,
        "train_scaled": train_scaled,
        "validation_scaled": validation_scaled,
        "train_labels": train_labels,
        "validation_labels": y[validation_indices],
        "head_indices": np.sort(head_indices),
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }


def _simulate_readout(
    backend: Any,
    circuit_info: dict[str, Any],
    input_rows: np.ndarray,
    quantum_parameters: np.ndarray,
    shots: int,
    simulator_seed: int,
) -> np.ndarray:
    outputs = {}
    for basis_index, basis in enumerate(READOUT_BASES):
        circuit = circuit_info["circuits"][basis]
        bound = []
        for row in input_rows:
            bindings = {
                parameter: float(value)
                for parameter, value in zip(circuit_info["input_parameters"], row)
            }
            bindings.update(
                {
                    parameter: float(value)
                    for parameter, value in zip(
                        circuit_info["quantum_parameters"], quantum_parameters
                    )
                }
            )
            bound.append(circuit.assign_parameters(bindings))
        result = backend.run(
            bound,
            shots=shots,
            seed_simulator=simulator_seed + basis_index,
        ).result()
        outputs[basis] = [
            result.get_counts(index) for index in range(len(bound))
        ]
    return np.asarray(
        [
            counts_to_readout(
                {basis: outputs[basis][i] for basis in READOUT_BASES},
                circuit_info["n_qubits"],
            )
            for i in range(len(input_rows))
        ],
        dtype=np.float64,
    )


def _head_probabilities(
    features: np.ndarray,
    head: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    W1, b1, W2, b2 = head
    hidden = np.maximum(0.0, features @ W1.T + b1)
    logits = hidden @ W2.T + b2
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    precision, recall, per_class_f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=np.arange(N_CLASSES), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "cross_entropy": float(
            log_loss(labels, probabilities, labels=np.arange(N_CLASSES))
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=np.arange(N_CLASSES)
        ).astype(int).tolist(),
        "per_class": [
            {
                "class_id": i,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(per_class_f1[i]),
            }
            for i in range(N_CLASSES)
        ],
        "prediction_counts": np.bincount(
            predictions, minlength=N_CLASSES
        ).astype(int).tolist(),
    }


def _fit_head(
    features: np.ndarray, labels: np.ndarray, hidden_size: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _fit_readout_mlp_classically(
        features,
        labels,
        n_classes=N_CLASSES,
        hidden_size=hidden_size,
        n_iters=1500,
        lr=0.3,
        seed=seed,
    )


def _train_one(
    backend: Any,
    circuit_info: dict[str, Any],
    split: dict[str, Any],
    seed: int,
    steps: int,
    shots: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, Any]:
    n_qubits = circuit_info["n_qubits"]
    n_features = circuit_info["n_features"]
    train_X = split["train_angles"][:, :n_features]
    validation_X = split["validation_angles"][:, :n_features]
    head_indices = split["head_indices"]
    quantum_parameters = np.random.default_rng(seed + 1000).normal(
        0.0, 0.05, circuit_info["n_quantum_parameters"]
    )
    head_features = _simulate_readout(
        backend, circuit_info, train_X[head_indices], quantum_parameters,
        shots, seed + 80000,
    )
    head = _fit_head(
        head_features,
        split["train_labels"][head_indices],
        circuit_info["hidden_size"],
        seed + 90000,
    )
    rng = np.random.default_rng(seed + 50000)
    simulator_seed = seed + 100000
    history = []
    train_y = split["train_labels"]

    def evaluate(indices: np.ndarray, params: np.ndarray, call_seed: int) -> float:
        features = _simulate_readout(
            backend, circuit_info, train_X[indices], params, shots, call_seed
        )
        probabilities = _head_probabilities(features, head)
        return float(
            -np.log(
                np.clip(probabilities[np.arange(len(indices)), train_y[indices]], 1e-12, 1)
            ).mean()
        )

    for step in range(1, steps + 1):
        indices = rng.choice(len(train_y), batch_size, replace=False)
        delta = rng.choice(np.array([-1.0, 1.0]), quantum_parameters.size)
        c_k = 0.1 / step**0.101
        a_k = learning_rate / step**0.602
        loss_plus = evaluate(indices, quantum_parameters + c_k * delta, simulator_seed)
        loss_minus = evaluate(
            indices, quantum_parameters - c_k * delta, simulator_seed + 1000
        )
        update = -a_k * ((loss_plus - loss_minus) / (2 * c_k)) * delta
        quantum_parameters += update
        history.append(
            {
                "step": step,
                "paired_loss": (loss_plus + loss_minus) / 2.0,
                "update_norm": float(np.linalg.norm(update)),
                "quantum_parameter_norm": float(np.linalg.norm(quantum_parameters)),
            }
        )
        simulator_seed += 2000

    validation_features = _simulate_readout(
        backend,
        circuit_info,
        validation_X,
        quantum_parameters,
        shots,
        simulator_seed + 1,
    )
    probabilities = _head_probabilities(validation_features, head)
    warm_circuits = len(head_indices) * len(READOUT_BASES)
    validation_circuits = len(validation_X) * len(READOUT_BASES)
    training_circuits = 2 * steps * batch_size * len(READOUT_BASES)
    return {
        "name": f"Q{n_qubits}_PCA{n_features}",
        "seed": seed,
        "steps_completed": steps,
        "training_curve": history,
        "validation": _metrics(split["validation_labels"], probabilities),
        "quantum_parameters": quantum_parameters.tolist(),
        "local_circuit_executions": (
            warm_circuits + training_circuits + validation_circuits
        ),
    }


def _svm_reference(split: dict[str, Any], seed: int) -> dict[str, Any]:
    result = {}
    for dimension in SCALE_SIZES:
        model = SVC(
            C=1000, kernel="rbf", gamma="scale", probability=True, random_state=seed
        )
        model.fit(split["train_scaled"][:, :dimension], split["train_labels"])
        probabilities = model.predict_proba(split["validation_scaled"][:, :dimension])
        result[str(dimension)] = _metrics(split["validation_labels"], probabilities)
    return result


def _summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_name: dict[str, list[dict[str, Any]]] = {}
    for row in runs:
        by_name.setdefault(row["name"], []).append(row)
    summary = {}
    for name, rows in by_name.items():
        summary[name] = {
            "seeds": [row["seed"] for row in rows],
            **{
                metric: {
                    "mean": float(np.mean([row["validation"][metric] for row in rows])),
                    "std": float(
                        np.std(
                            [row["validation"][metric] for row in rows],
                            ddof=1 if len(rows) > 1 else 0,
                        )
                    ),
                }
                for metric in ("balanced_accuracy", "macro_f1", "cross_entropy")
            },
        }
    q8 = {row["seed"]: row for row in by_name.get("Q8_PCA8", [])}
    for name, rows in by_name.items():
        if name == "Q8_PCA8":
            continue
        summary[name]["paired_vs_Q8"] = {
            str(row["seed"]): {
                metric: float(
                    row["validation"][metric]
                    - q8[row["seed"]]["validation"][metric]
                )
                for metric in ("balanced_accuracy", "macro_f1")
            }
            for row in rows
        }
    return summary


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_study(profile: str) -> Path:
    estimate = estimate_profile(profile)
    settings = PROFILES[profile]
    X, y, integrity = load_train_only()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = OUTPUT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    backend, circuits = {}, {}
    for n_qubits in SCALE_SIZES:
        backend[n_qubits], circuits[n_qubits] = build_measurement_circuits(n_qubits)
    results = {
        "run_id": run_id,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "integrity": integrity,
        "profile_estimate": estimate,
        "configuration": {
            "architecture": "3-layer local angle data re-uploading",
            "input_map": "pi * tanh(StandardScaler(PCA_train_only) / 2)",
            "ansatz": "trainable RY/RZ per qubit, linear nearest-neighbor CX",
            "readout": "local X/Y/Z expectations and neighbor XX/YY/ZZ",
            "readout_bases": list(READOUT_BASES),
            "head_strategy": "train on initial TRAIN measurements, then freeze",
            "optimizer": "SPSA on quantum parameters only",
            "seeds": list(settings["seeds"]),
            "steps": settings["steps"],
            "shots": settings["shots"],
            "batch_size": settings["batch_size"],
            "learning_rate": settings["learning_rate"],
            "circuits": {
                str(q): {
                    key: value
                    for key, value in info.items()
                    if key not in {"circuits", "input_parameters", "quantum_parameters"}
                }
                for q, info in circuits.items()
            },
        },
        "svm_reference": {},
        "runs": [],
    }
    _atomic_json(run_dir / "results.json", results)
    started = time.monotonic()
    try:
        for seed in settings["seeds"]:
            split = _prepare_split(X, y, seed)
            results["svm_reference"][str(seed)] = _svm_reference(split, seed)
            for n_qubits in SCALE_SIZES:
                row = _train_one(
                    backend[n_qubits],
                    circuits[n_qubits],
                    split,
                    seed,
                    settings["steps"],
                    settings["shots"],
                    settings["batch_size"],
                    settings["learning_rate"],
                )
                results["runs"].append(row)
                results["summary"] = _summary(results["runs"])
                _atomic_json(run_dir / "results.json", results)
                print(
                    f"{seed=} {row['name']} BA="
                    f"{row['validation']['balanced_accuracy']:.4f}",
                    flush=True,
                )
        results["status"] = "completed"
        results["elapsed_seconds"] = time.monotonic() - started
        results["local_circuit_executions_total"] = sum(
            row["local_circuit_executions"] for row in results["runs"]
        )
        results["local_shots_total"] = (
            results["local_circuit_executions_total"] * settings["shots"]
        )
        _atomic_json(run_dir / "results.json", results)
        _atomic_json(
            run_dir / "run_manifest.json",
            {
                "run_id": run_id,
                "status": "completed",
                "train_only": True,
                "test_accessed": False,
                "ibm_jobs_submitted": False,
                "elapsed_seconds": results["elapsed_seconds"],
            },
        )
    except Exception as exc:
        results["status"] = "failed"
        results["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_json(run_dir / "results.json", results)
        _atomic_json(
            run_dir / "run_manifest.json",
            {
                "run_id": run_id,
                "status": "failed",
                "test_accessed": False,
                "ibm_jobs_submitted": False,
                "error": results["error"],
            },
        )
        raise
    return run_dir


def compile_only_preflight(profile: str) -> dict[str, Any]:
    estimate = estimate_profile(profile)
    circuits = {}
    for n_qubits in SCALE_SIZES:
        backend, info = build_measurement_circuits(n_qubits)
        circuits[str(n_qubits)] = {
            key: value
            for key, value in info.items()
            if key not in {"circuits", "input_parameters", "quantum_parameters"}
        }
        del backend
    return {
        "status": "compile_only",
        "profile_estimate": estimate,
        "circuits": circuits,
        "dataset_loaded": False,
        "test_accessed": False,
        "ibm_jobs_submitted": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="screen")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the local Aer experiment; without this flag only compile circuits.",
    )
    args = parser.parse_args()
    if args.execute:
        print(run_study(args.profile), flush=True)
    else:
        print(json.dumps(compile_only_preflight(args.profile), indent=2), flush=True)


if __name__ == "__main__":
    main()
