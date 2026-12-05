"""Train-only Aer/MPS study of QNIM qubit and input-dimension scaling."""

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

from src.infrastructure.qiskit_vqc_trainer import (
    _build_feature_map_and_ansatz,
    _fit_readout_mlp_classically,
    _qubit_readout_features,
    chebyshev_preprocess,
    compute_chebyshev_stats,
)

DATASET_DIR = ROOT / "results" / "scaling_study" / "qnim_q1_6_dataset_v2_pca64"
OUTPUT_ROOT = ROOT / "results" / "scaling_study" / "qnim_aer_scaling_study_v1"
N_CLASSES = 13
READOUT_MODE = "marginals_zz_neighbors"
REFIT_ABLATION_CONFIGS = {"Q8_PCA8", "Q20_PCA20", "Q20_PCA8"}


def model_configurations() -> list[dict[str, int | str]]:
    return [
        {"name": f"Q{q}_PCA{pca}", "qubits": q, "pca_components": pca}
        for q, pca in (
            (8, 8),
            (12, 12),
            (16, 16),
            (20, 20),
            (12, 8),
            (16, 8),
            (20, 8),
        )
    ]


def hidden_size_for_qubits(n_qubits: int) -> int:
    return {8: 12, 12: 9, 16: 8, 20: 7}[n_qubits]


def mlp_parameter_count(n_features: int, n_classes: int, hidden_size: int) -> int:
    return hidden_size * (n_features + 1) + n_classes * (hidden_size + 1)


def grouped_train_validation_split(
    labels: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    train_indices, validation_indices = next(
        splitter.split(np.zeros(labels.size), labels)
    )
    if np.intersect1d(train_indices, validation_indices).size:
        raise RuntimeError("TRAIN and internal validation groups overlap")
    if not np.all(np.bincount(labels[validation_indices], minlength=N_CLASSES) == 40):
        raise RuntimeError("Expected 40 validation examples per class")
    return train_indices, validation_indices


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

    hashes = {}
    arrays = {}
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
    if not np.isfinite(X).all():
        raise ValueError("TRAIN features contain non-finite values")
    if not np.array_equal(np.unique(y), np.arange(N_CLASSES)):
        raise ValueError("TRAIN labels must contain class IDs 0 through 12")
    if not np.all(np.bincount(y, minlength=N_CLASSES) == 200):
        raise ValueError("TRAIN must contain 200 examples per class")
    return X, y.astype(np.int64, copy=False), {
        "dataset_id": manifest["dataset_id"],
        "dataset_manifest_sha256": _sha256_file(manifest_path),
        "train_file_sha256": hashes,
        "train_shape": list(X.shape),
        "class_counts": np.bincount(y, minlength=N_CLASSES).astype(int).tolist(),
        "grouping": (
            "one group per TRAIN row; the dataset does not persist source-group IDs"
        ),
        "test_accessed": False,
        "ibm_jobs_submitted": False,
    }


def _balanced_indices(
    labels: np.ndarray, per_class: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = [
        rng.choice(np.flatnonzero(labels == class_id), per_class, replace=False)
        for class_id in range(N_CLASSES)
    ]
    return np.sort(np.concatenate(selected)).astype(np.int64)


def _prepare_seed_data(
    X: np.ndarray, y: np.ndarray, seed: int
) -> dict[str, Any]:
    train_idx, validation_idx = grouped_train_validation_split(y, seed)
    pca = PCA(n_components=20, svd_solver="randomized", random_state=seed)
    train_pca = pca.fit_transform(X[train_idx])
    validation_pca = pca.transform(X[validation_idx])
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_pca)
    validation_scaled = scaler.transform(validation_pca)
    stats = compute_chebyshev_stats(train_scaled)
    train_angles = chebyshev_preprocess(train_scaled, stats=stats)
    validation_angles = chebyshev_preprocess(validation_scaled, stats=stats)

    train_labels = y[train_idx]
    head_indices = _balanced_indices(train_labels, per_class=40, seed=seed + 100)
    refit_indices = _balanced_indices(train_labels, per_class=20, seed=seed + 200)
    return {
        "train_indices": train_idx,
        "validation_indices": validation_idx,
        "train_scaled": train_scaled,
        "validation_scaled": validation_scaled,
        "train_angles": train_angles,
        "validation_angles": validation_angles,
        "train_labels": train_labels,
        "validation_labels": y[validation_idx],
        "head_indices": head_indices,
        "refit_indices": refit_indices,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "split_counts": {
            "train": np.bincount(train_labels, minlength=N_CLASSES).astype(int).tolist(),
            "validation": np.bincount(y[validation_idx], minlength=N_CLASSES).astype(int).tolist(),
        },
        "split_indices": {
            "train": train_idx.astype(int).tolist(),
            "validation": validation_idx.astype(int).tolist(),
        },
    }


def _build_simulator_circuits() -> tuple[Any, dict[str, dict[str, Any]]]:
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    backend = AerSimulator(method="matrix_product_state")
    circuits = {}
    for config in model_configurations():
        name = str(config["name"])
        n_qubits = int(config["qubits"])
        n_features = int(config["pca_components"])
        circuit, x_params, ansatz_params = _build_feature_map_and_ansatz(
            n_qubits,
            n_features=n_features,
            feature_map_reps=2,
            ansatz_reps=1,
            entanglement="linear",
        )
        if len(x_params) != n_features or len(ansatz_params) != 4 * n_qubits:
            raise RuntimeError(f"Unexpected circuit parameter count for {name}")
        measured = circuit.copy()
        measured.measure_all()
        compiled = transpile(
            measured,
            backend=backend,
            initial_layout=list(range(n_qubits)),
            optimization_level=1,
            seed_transpiler=42,
        )
        if compiled.num_parameters != n_features + 4 * n_qubits:
            raise RuntimeError(f"Transpilation changed parameter count for {name}")
        operations = {key: int(value) for key, value in compiled.count_ops().items()}
        circuits[name] = {
            "circuit": compiled,
            "x_params": x_params,
            "ansatz_params": ansatz_params,
            "n_features": n_features,
            "n_qubits": n_qubits,
            "hidden_size": hidden_size_for_qubits(n_qubits),
            "readout_features": 2 * n_qubits - 1,
            "mlp_parameters": mlp_parameter_count(
                2 * n_qubits - 1,
                N_CLASSES,
                hidden_size_for_qubits(n_qubits),
            ),
            "quantum_parameters": len(ansatz_params),
            "depth": int(compiled.depth()),
            "gate_counts": operations,
        }
    return backend, circuits


def _simulate_counts(
    backend: Any,
    circuit_info: dict[str, Any],
    input_angles: np.ndarray,
    quantum_parameters: np.ndarray,
    shots: int,
    simulator_seed: int,
) -> list[dict[str, int]]:
    bound_circuits = []
    for row in input_angles:
        bindings = {
            parameter: float(value)
            for parameter, value in zip(circuit_info["x_params"], row)
        }
        bindings.update(
            {
                parameter: float(value)
                for parameter, value in zip(
                    circuit_info["ansatz_params"], quantum_parameters
                )
            }
        )
        bound_circuits.append(circuit_info["circuit"].assign_parameters(bindings))
    result = backend.run(
        bound_circuits,
        shots=shots,
        seed_simulator=simulator_seed,
    ).result()
    return [result.get_counts(index) for index in range(len(bound_circuits))]


def _features_from_counts(
    count_rows: list[dict[str, int]], n_qubits: int
) -> np.ndarray:
    return np.asarray(
        [
            _qubit_readout_features(counts, n_qubits, READOUT_MODE)
            for counts in count_rows
        ],
        dtype=np.float64,
    )


def _head_probabilities(
    features: np.ndarray, head: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
) -> np.ndarray:
    W1, b1, W2, b2 = head
    hidden = np.maximum(0.0, features @ W1.T + b1)
    logits = hidden @ W2.T + b2
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _fit_head(
    features: np.ndarray,
    labels: np.ndarray,
    hidden_size: int,
    seed: int,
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


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    precision, recall, per_class_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(N_CLASSES),
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "cross_entropy": float(log_loss(labels, probabilities, labels=np.arange(N_CLASSES))),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=np.arange(N_CLASSES)
        ).astype(int).tolist(),
        "per_class": [
            {
                "class_id": class_id,
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(per_class_f1[class_id]),
            }
            for class_id in range(N_CLASSES)
        ],
        "prediction_counts": np.bincount(predictions, minlength=N_CLASSES)
        .astype(int)
        .tolist(),
    }


def _train_variant(
    *,
    backend: Any,
    circuit_info: dict[str, Any],
    seed_data: dict[str, Any],
    initial_quantum_parameters: np.ndarray,
    initial_head: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    steps: int,
    shots: int,
    batch_size: int,
    learning_rate: float,
    refit_every: int,
    seed: int,
) -> dict[str, Any]:
    quantum_parameters = initial_quantum_parameters.copy()
    head = tuple(block.copy() for block in initial_head)
    train_angles = seed_data["train_angles"][:, : circuit_info["n_features"]]
    train_labels = seed_data["train_labels"]
    training_rng = np.random.default_rng(seed + 50000)
    simulator_rng = np.random.default_rng(seed + 60000 + refit_every)
    history = []
    head_refits = []
    n_samples = len(train_labels)

    def evaluate(indices: np.ndarray, parameters: np.ndarray) -> float:
        counts = _simulate_counts(
            backend,
            circuit_info,
            train_angles[indices],
            parameters,
            shots,
            int(simulator_rng.integers(1, 2**31 - 1)),
        )
        features = _features_from_counts(counts, circuit_info["n_qubits"])
        probs = _head_probabilities(features, head)
        return float(
            -np.log(np.clip(probs[np.arange(len(indices)), train_labels[indices]], 1e-12, 1))
            .mean()
        )

    for step in range(1, steps + 1):
        indices = training_rng.choice(n_samples, size=batch_size, replace=False)
        delta = training_rng.choice(np.array([-1.0, 1.0]), size=quantum_parameters.size)
        c_k = 0.1 / (step**0.101)
        a_k = learning_rate / (step**0.602)
        loss_plus = evaluate(indices, quantum_parameters + c_k * delta)
        loss_minus = evaluate(indices, quantum_parameters - c_k * delta)
        gradient = ((loss_plus - loss_minus) / (2 * c_k)) * delta
        update = -a_k * gradient
        quantum_parameters += update
        history.append(
            {
                "step": step,
                "loss_plus": loss_plus,
                "loss_minus": loss_minus,
                "paired_loss": (loss_plus + loss_minus) / 2,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "update_norm": float(np.linalg.norm(update)),
                "quantum_parameter_norm": float(np.linalg.norm(quantum_parameters)),
            }
        )

        if refit_every and step % refit_every == 0:
            refit_indices = seed_data["refit_indices"]
            refit_counts = _simulate_counts(
                backend,
                circuit_info,
                train_angles[refit_indices],
                quantum_parameters,
                shots,
                int(simulator_rng.integers(1, 2**31 - 1)),
            )
            refit_features = _features_from_counts(
                refit_counts, circuit_info["n_qubits"]
            )
            head = _fit_head(
                refit_features,
                train_labels[refit_indices],
                circuit_info["hidden_size"],
                seed + 70000 + step,
            )
            refit_probabilities = _head_probabilities(refit_features, head)
            refit_loss = float(
                log_loss(
                    train_labels[refit_indices],
                    refit_probabilities,
                    labels=np.arange(N_CLASSES),
                )
            )
            head_refits.append({"step": step, "training_cross_entropy": refit_loss})

    validation_angles = seed_data["validation_angles"][:, : circuit_info["n_features"]]
    validation_counts = _simulate_counts(
        backend,
        circuit_info,
        validation_angles,
        quantum_parameters,
        shots,
        int(simulator_rng.integers(1, 2**31 - 1)),
    )
    validation_features = _features_from_counts(
        validation_counts, circuit_info["n_qubits"]
    )
    probabilities = _head_probabilities(validation_features, head)
    return {
        "name": str(circuit_info["name"]),
        "seed": seed,
        "head_strategy": (
            f"refit_every_{refit_every}" if refit_every else "fixed_after_warm_start"
        ),
        "steps_completed": steps,
        "local_circuit_executions": (
            2 * steps * batch_size
            + len(head_refits) * len(seed_data["refit_indices"])
            + len(seed_data["validation_labels"])
        ),
        "training_curve": history,
        "head_refits": head_refits,
        "validation": _metrics(seed_data["validation_labels"], probabilities),
        "final_quantum_parameter_norm": float(np.linalg.norm(quantum_parameters)),
        "final_quantum_parameters": quantum_parameters.tolist(),
        "final_head": [block.tolist() for block in head],
    }


def _svm_reference(
    seed_data: dict[str, Any],
    seed: int,
    dimensions: tuple[int, ...] = (8, 12, 16, 20),
) -> dict[str, Any]:
    result = {}
    train_y = seed_data["train_labels"]
    val_y = seed_data["validation_labels"]
    for dimension in dimensions:
        train_X = seed_data["train_scaled"][:, :dimension]
        validation_X = seed_data["validation_scaled"][:, :dimension]
        model = SVC(
            C=1000,
            kernel="rbf",
            gamma="scale",
            probability=True,
            random_state=seed,
        )
        model.fit(train_X, train_y)
        probabilities = model.predict_proba(validation_X)
        result[str(dimension)] = _metrics(val_y, probabilities)
    return result


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault((run["name"], run["head_strategy"]), []).append(run)
    summary = {}
    for (name, strategy), rows in grouped.items():
        summary[f"{name}/{strategy}"] = {
            "seeds": [row["seed"] for row in rows],
            **{
                metric: {
                    "mean": float(
                        np.mean([row["validation"][metric] for row in rows])
                    ),
                    "std": float(
                        np.std([row["validation"][metric] for row in rows], ddof=1)
                    )
                    if len(rows) > 1
                    else 0.0,
                }
                for metric in ("balanced_accuracy", "macro_f1", "cross_entropy")
            },
        }
    return summary


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_study(
    *,
    seeds: tuple[int, ...] = (42, 43, 44),
    steps: int = 50,
    shots: int = 256,
    batch_size: int = 16,
    head_refit_every: int = 10,
    learning_rate: float = 0.05,
) -> Path:
    if (
        not seeds
        or steps < 1
        or shots < 1
        or batch_size < 1
        or head_refit_every < 0
        or learning_rate <= 0
    ):
        raise ValueError("Seeds, steps, shots, batch size, and learning rate must be positive")
    X, y, integrity = load_train_only()
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    run_dir = OUTPUT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    backend, circuits = _build_simulator_circuits()
    started = time.monotonic()
    results: dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "integrity": integrity,
        "configuration": {
            "simulator": "Aer matrix_product_state",
            "hardware_execution": False,
            "feature_map": "ZZFeatureMap",
            "feature_map_reps": 2,
            "ansatz": "EfficientSU2",
            "ansatz_reps": 1,
            "entanglement": "linear",
            "readout": READOUT_MODE,
            "shots": shots,
            "spsa_steps": steps,
            "spsa_batch_size": batch_size,
            "spsa_learning_rate": learning_rate,
            "spsa_perturbation": 0.1,
            "head_refit_every": head_refit_every,
            "head_initialization_examples_per_class": 40,
            "head_refit_examples_per_class": 20,
            "seeds": list(seeds),
            "configurations": [
                {"name": name, **{
                    key: value
                    for key, value in circuit_info.items()
                    if key not in {"circuit", "x_params", "ansatz_params"}
                }}
                for name, circuit_info in circuits.items()
            ],
        },
        "svm_reference": {},
        "runs": [],
    }
    _atomic_json(run_dir / "results.json", results)
    _atomic_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "status": "running",
            "train_only": True,
            "test_accessed": False,
            "ibm_jobs_submitted": False,
            "output_directory_created_new": True,
        },
    )

    try:
        for seed in seeds:
            seed_data = _prepare_seed_data(X, y, seed)
            results["svm_reference"][str(seed)] = _svm_reference(seed_data, seed)
            results.setdefault("seed_diagnostics", {})[str(seed)] = {
                "train_examples": len(seed_data["train_indices"]),
                "validation_examples": len(seed_data["validation_indices"]),
                "train_class_counts": seed_data["split_counts"]["train"],
                "validation_class_counts": seed_data["split_counts"]["validation"],
                "pca_explained_variance_ratio_first_20": (
                    seed_data["pca_explained_variance_ratio"]
                ),
            }
            _atomic_json(run_dir / f"split_seed_{seed}.json", {
                "seed": seed,
                "train_indices": seed_data["split_indices"]["train"],
                "validation_indices": seed_data["split_indices"]["validation"],
                "class_counts": seed_data["split_counts"],
            })

            for config in model_configurations():
                name = str(config["name"])
                circuit_info = circuits[name]
                n_features = circuit_info["n_features"]
                train_angles = seed_data["train_angles"][:, :n_features]
                head_indices = seed_data["head_indices"]
                initial_quantum_parameters = np.random.default_rng(
                    seed + 1000
                ).uniform(-np.pi, np.pi, circuit_info["quantum_parameters"])
                head_counts = _simulate_counts(
                    backend,
                    circuit_info,
                    train_angles[head_indices],
                    initial_quantum_parameters,
                    shots,
                    seed + 80000,
                )
                head_features = _features_from_counts(
                    head_counts, circuit_info["n_qubits"]
                )
                initial_head = _fit_head(
                    head_features,
                    seed_data["train_labels"][head_indices],
                    circuit_info["hidden_size"],
                    seed + 90000,
                )

                main_run = _train_variant(
                    backend=backend,
                    circuit_info={**circuit_info, "name": name},
                    seed_data=seed_data,
                    initial_quantum_parameters=initial_quantum_parameters,
                    initial_head=initial_head,
                    steps=steps,
                    shots=shots,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    refit_every=head_refit_every,
                    seed=seed,
                )
                results["runs"].append(main_run)

                if head_refit_every and name in REFIT_ABLATION_CONFIGS:
                    fixed_head_run = _train_variant(
                        backend=backend,
                        circuit_info={**circuit_info, "name": name},
                        seed_data=seed_data,
                        initial_quantum_parameters=initial_quantum_parameters,
                        initial_head=initial_head,
                        steps=steps,
                        shots=shots,
                        batch_size=batch_size,
                        learning_rate=learning_rate,
                        refit_every=0,
                        seed=seed,
                    )
                    results["runs"].append(fixed_head_run)

                results["summary"] = _aggregate_runs(results["runs"])
                _atomic_json(run_dir / "results.json", results)
                print(
                    f"{seed=} {name}: "
                    f"BA={main_run['validation']['balanced_accuracy']:.4f}, "
                    f"macro-F1={main_run['validation']['macro_f1']:.4f}; "
                    f"completed {len(results['runs'])} run variants",
                    flush=True,
                )

        results["local_circuit_executions_total"] = (
            sum(row["local_circuit_executions"] for row in results["runs"])
            + len(seeds) * len(circuits) * len(seed_data["head_indices"])
        )
        results["local_shots_total"] = (
            results["local_circuit_executions_total"] * shots
        )
        results["status"] = "completed"
        results["elapsed_seconds"] = time.monotonic() - started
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
                "completed_run_variants": len(results["runs"]),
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
                "train_only": True,
                "test_accessed": False,
                "ibm_jobs_submitted": False,
                "error": results["error"],
            },
        )
        raise
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--head-refit-every", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    print(
        run_study(
            seeds=tuple(args.seeds),
            steps=args.steps,
            shots=args.shots,
            batch_size=args.batch_size,
            head_refit_every=args.head_refit_every,
            learning_rate=args.learning_rate,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
