"""Run an isolated, TRAIN-only MB-RUN simulation study."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from qiskit_aer import AerSimulator
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_qnim_aer_scaling_study_v2 import load_train_only
from src.infrastructure.mbrun.convex_head import ConvexHead, fit_convex_head
from src.infrastructure.mbrun.evaluation_stats import (
    classification_metrics,
    paired_bootstrap_difference,
)
from src.infrastructure.mbrun.exact_features import exact_features
from src.infrastructure.mbrun.mbrun_circuit import build_mbrun_circuit
from src.infrastructure.mbrun.profiled_trainer import train_profiled
from src.infrastructure.mbrun.scaling_spec import MBRunSpec

OUTPUT_ROOT = ROOT / "results" / "hardware_research" / "mbrun" / "runs"
SPLIT_SEED = 1337
SUBSET_SEED = 2025
MODEL_SEEDS = (42, 43, 44)
QUBIT_SIZES = (8, 16, 24)
CODE_FILES = (
    "scripts/run_mbrun_local_study.py",
    "src/infrastructure/mbrun/scaling_spec.py",
    "src/infrastructure/mbrun/mbrun_circuit.py",
    "src/infrastructure/mbrun/observables.py",
    "src/infrastructure/mbrun/exact_features.py",
    "src/infrastructure/mbrun/convex_head.py",
    "src/infrastructure/mbrun/profiled_trainer.py",
    "src/infrastructure/mbrun/evaluation_stats.py",
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_joblib(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(value, temporary)
    temporary.replace(path)


def _stratified_indices(
    labels: np.ndarray,
    source_indices: np.ndarray,
    per_class: int,
    rng: np.random.Generator,
) -> np.ndarray:
    selected = []
    for label in np.unique(labels):
        candidates = source_indices[labels[source_indices] == label]
        if len(candidates) < per_class:
            raise ValueError(f"Not enough TRAIN rows for class {label}")
        selected.extend(
            rng.choice(candidates, size=per_class, replace=False).tolist()
        )
    return np.asarray(selected, dtype=np.int64)


def _split_train_indices(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SPLIT_SEED
    )
    train_indices, validation_indices = next(
        splitter.split(np.zeros((len(labels), 1)), labels)
    )
    return train_indices.astype(np.int64), validation_indices.astype(np.int64)


def _input_angles(
    train_raw: np.ndarray,
    validation_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, PCA, StandardScaler]:
    pca = PCA(n_components=24, svd_solver="randomized", random_state=42)
    train_pca = pca.fit_transform(train_raw)
    validation_pca = pca.transform(validation_raw)
    scaler = StandardScaler().fit(train_pca)
    train_scaled = scaler.transform(train_pca)
    validation_scaled = scaler.transform(validation_pca)
    return (
        np.pi * np.tanh(train_scaled / 2.0),
        np.pi * np.tanh(validation_scaled / 2.0),
        pca,
        scaler,
    )


def _estimate_local_circuits(
    *,
    smoke: bool,
    seeds: int,
    head_per_class: int,
    optimizer_per_class: int,
    validation_per_class: int,
) -> int:
    steps = 1 if smoke else 8
    batch_size = 26 if smoke else 52
    lbfgs_steps = 1 if smoke else 4
    validation_rows = (40 - validation_per_class) * 13
    validation_total = 40 * 13
    optimizer_rows = optimizer_per_class * 13
    half_rows = max(1, optimizer_rows // 26) * 13
    total = 0
    for q in QUBIT_SIZES:
        parameters = 8 * q
        initial_and_final = head_per_class * 13 + validation_total
        untrained = initial_and_final
        if smoke:
            total += untrained
            if q != 8:
                continue
        gradient_diagnostic = 2 * (
            2 * parameters * half_rows + half_rows
        )
        adam = (
            initial_and_final
            + gradient_diagnostic
            + steps * (2 * parameters * batch_size + batch_size)
            + validation_rows
            + steps * validation_rows
            + validation_total
        )
        lbfgs = (
            initial_and_final
            + gradient_diagnostic
            + (lbfgs_steps + 1)
            * (2 * parameters * optimizer_rows + optimizer_rows)
            + validation_rows
            + lbfgs_steps * validation_rows
            + validation_total
        )
        no_cz_adam = adam
        if smoke:
            total += adam
        else:
            total += untrained + adam + lbfgs + no_cz_adam
    return total * seeds


def _metric_record(
    labels: np.ndarray, probabilities: np.ndarray
) -> dict[str, Any]:
    return classification_metrics(labels, probabilities)


def _fit_classical_controls(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    *,
    q: int,
    seed: int,
) -> dict[str, Any]:
    scaler = StandardScaler().fit(train_features)
    train_scaled = scaler.transform(train_features)
    validation_scaled = scaler.transform(validation_features)
    logistic = LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000, random_state=seed
    ).fit(train_scaled, train_labels)
    svm = SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        probability=True,
        random_state=seed,
    ).fit(train_scaled, train_labels)
    rff = RBFSampler(
        gamma=1.0 / q,
        n_components=6 * q - 3,
        random_state=seed,
    )
    rff_train = rff.fit_transform(train_scaled)
    rff_validation = rff.transform(validation_scaled)
    rff_head = LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000, random_state=seed
    ).fit(rff_train, train_labels)
    return {
        "pca_logistic": _metric_record(
            validation_labels, logistic.predict_proba(validation_scaled)
        ),
        "rbf_svm": _metric_record(
            validation_labels, svm.predict_proba(validation_scaled)
        ),
        "random_fourier_features": _metric_record(
            validation_labels, rff_head.predict_proba(rff_validation)
        ),
        "models": {
            "pca_scaler": scaler,
            "pca_logistic": logistic,
            "rbf_svm": svm,
            "rff": rff,
            "rff_scaler": scaler,
            "rff_head": rff_head,
        },
    }


def _evaluate_head(
    backend: Any,
    built: Any,
    angles: np.ndarray,
    theta: np.ndarray,
    head: ConvexHead,
) -> tuple[np.ndarray, np.ndarray]:
    features = exact_features(backend, built, angles, theta)
    return features, head.predict_proba(features)


def _prepare_run(
    run_dir: Path,
    *,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    X, y, source_metadata = load_train_only()
    split_train, split_validation = _split_train_indices(y)
    rng = np.random.default_rng(SUBSET_SEED)
    head_per_class = 2 if smoke else 40
    optimizer_per_class = 2 if smoke else 20
    validation_per_class = 1 if smoke else 5

    head_indices = _stratified_indices(
        y, split_train, head_per_class, rng
    )
    remaining = np.setdiff1d(split_train, head_indices, assume_unique=False)
    optimizer_indices = _stratified_indices(
        y, remaining, optimizer_per_class, rng
    )
    hardware_validation_indices = _stratified_indices(
        y, split_validation, validation_per_class, rng
    )
    selection_validation_indices = np.setdiff1d(
        split_validation, hardware_validation_indices, assume_unique=False
    )
    if np.intersect1d(head_indices, optimizer_indices).size:
        raise RuntimeError("Warm-start and quantum-training TRAIN rows overlap")
    if np.intersect1d(split_validation, split_train).size:
        raise RuntimeError("Validation rows overlap the TRAIN fit partition")
    if np.intersect1d(
        selection_validation_indices, hardware_validation_indices
    ).size:
        raise RuntimeError("Selection and hardware validation rows overlap")

    train_angles, validation_angles, pca, scaler = _input_angles(
        X[split_train], X[split_validation]
    )
    train_row_to_local = {int(index): row for row, index in enumerate(split_train)}
    validation_row_to_local = {
        int(index): row for row, index in enumerate(split_validation)
    }
    head_local = np.asarray([train_row_to_local[int(i)] for i in head_indices])
    optimizer_local = np.asarray(
        [train_row_to_local[int(i)] for i in optimizer_indices]
    )
    hardware_validation_local = np.asarray(
        [validation_row_to_local[int(i)] for i in hardware_validation_indices]
    )
    selection_validation_local = np.asarray(
        [validation_row_to_local[int(i)] for i in selection_validation_indices]
    )
    state = {
        "source": source_metadata,
        "source_rows": int(len(y)),
        "split_seed": SPLIT_SEED,
        "subset_seed": SUBSET_SEED,
        "fit_train_indices": split_train,
        "validation_pool_indices": split_validation,
        "selection_validation_indices": selection_validation_indices,
        "head_indices": head_indices,
        "optimizer_indices": optimizer_indices,
        "hardware_validation_indices": hardware_validation_indices,
        "head_local": head_local,
        "optimizer_local": optimizer_local,
        "hardware_validation_local": hardware_validation_local,
        "selection_validation_local": selection_validation_local,
        "train_angles": train_angles,
        "validation_angles": validation_angles,
        "pca": pca,
        "scaler": scaler,
        "y": y,
    }

    config = {
        "study": "MB-RUN local controlled study",
        "study_version": 1,
        "study_profile": "smoke" if smoke else "full",
        "data_scope": "immutable TRAIN source only; 80/20 stratified internal split",
        "test_accessed": False,
        "ibm_service_initialized": False,
        "qpu_jobs_submitted": False,
        "qpu_runtime_consumed": False,
        "qubit_sizes": list(QUBIT_SIZES),
        "depth": 4,
        "pca_components_fit": 24,
        "encoding": "pi * tanh(StandardScaler(PCA24(x))/2)",
        "warm_start_examples_per_class": head_per_class,
        "quantum_optimizer_examples_per_class": optimizer_per_class,
        "validation_examples_per_class": validation_per_class,
        "estimated_local_circuit_evaluations_upper_bound": _estimate_local_circuits(
            smoke=smoke,
            seeds=1 if smoke else len(MODEL_SEEDS),
            head_per_class=head_per_class,
            optimizer_per_class=optimizer_per_class,
            validation_per_class=validation_per_class,
        ),
        "selection_validation_reserved_for_early_stopping": True,
        "model_seeds": [MODEL_SEEDS[0]] if smoke else list(MODEL_SEEDS),
        "smoke_trained_sizes": [8] if smoke else [],
        "optimizer_profiles": {
            "adam_steps": 1 if smoke else 8,
            "adam_batch_size": 26 if smoke else 52,
            "adam_learning_rate": 0.02,
            "lbfgs_steps": 1 if smoke else 4,
        },
        "head": "L2 multinomial LogisticRegression, C=1.0, fitted on initial exact MB-RUN features, frozen during circuit optimization",
        "classical_controls": [
            "PCA multinomial logistic",
            "PCA RBF SVM",
            "PCA Random Fourier Features + logistic",
        ],
        "circuits": "AerSimulator(method='matrix_product_state'), exact expectation features",
    }
    config_hash = _sha256_bytes(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    )
    code_hashes = {
        file: _sha256_file(ROOT / file) for file in CODE_FILES
    }
    split_hashes = {
        name: _sha256_array(state[name])
        for name in (
            "fit_train_indices",
            "validation_pool_indices",
            "selection_validation_indices",
            "head_indices",
            "optimizer_indices",
            "hardware_validation_indices",
        )
    }
    preprocessing_hashes = {
        "pca_fit_rows": int(len(split_train)),
        "pca_components": 24,
        "pca_mean_sha256": _sha256_array(pca.mean_),
        "pca_components_sha256": _sha256_array(pca.components_),
        "scaler_mean_sha256": _sha256_array(scaler.mean_),
        "scaler_scale_sha256": _sha256_array(scaler.scale_),
    }
    if resume:
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("Cannot resume a run without its manifest")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("configuration_sha256") != config_hash:
            raise ValueError("Resume configuration differs from the original run")
        if previous.get("code_sha256") != code_hashes:
            raise ValueError("Resume code differs from the original run")
        if previous.get("split_sha256") != split_hashes:
            raise ValueError("Resume split hashes differ from the original run")
        if previous.get("input_preprocessing") != preprocessing_hashes:
            raise ValueError("Resume preprocessing differs from the original run")
        manifest = previous
    else:
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "run_id": run_dir.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": config,
            "configuration_sha256": config_hash,
            "source_dataset": source_metadata,
            "split_sha256": split_hashes,
            "input_preprocessing": preprocessing_hashes,
            "code_sha256": code_hashes,
            "status": "running",
            "completed_models": [],
        }
        np.savez_compressed(
            run_dir / "preprocessing.npz",
            pca_components=pca.components_,
            pca_mean=pca.mean_,
            pca_explained_variance=pca.explained_variance_,
            scaler_mean=scaler.mean_,
            scaler_scale=scaler.scale_,
        )
        np.savez_compressed(
            run_dir / "indices.npz",
            fit_train_indices=split_train,
            validation_indices=split_validation,
            selection_validation_indices=selection_validation_indices,
            head_indices=head_indices,
            optimizer_indices=optimizer_indices,
            hardware_validation_indices=hardware_validation_indices,
        )
        _atomic_json(run_dir / "manifest.json", manifest)
    state["manifest"] = manifest
    return state


def _run_model(
    run_dir: Path,
    backend: Any,
    state: dict[str, Any],
    *,
    n_qubits: int,
    seed: int,
    variant: str,
    smoke: bool,
) -> dict[str, Any]:
    y = state["y"]
    q = n_qubits
    built = build_mbrun_circuit(
        MBRunSpec(q, seed=seed),
        include_entanglement=variant != "adam_no_cz",
    )
    rng = np.random.default_rng(seed)
    initial = rng.uniform(
        -0.15, 0.15, size=len(built.quantum_parameters)
    )
    train_angles = state["train_angles"][:, :q]
    head_rows = state["head_local"]
    optimizer_rows = state["optimizer_local"]
    hardware_validation_rows = state["hardware_validation_local"]
    fixed_validation_rows = state["selection_validation_local"]
    head_features = exact_features(
        backend, built, train_angles[head_rows], initial, batch_size=16
    )
    head = fit_convex_head(
        head_features, y[state["head_indices"]], regularization_C=1.0, seed=seed
    )
    hardware_validation_angles = state["validation_angles"][
        hardware_validation_rows, :q
    ]
    hardware_validation_y = y[state["hardware_validation_indices"]]
    full_validation_angles = state["validation_angles"][
        fixed_validation_rows, :q
    ]
    full_validation_y = y[state["selection_validation_indices"]]
    untrained_features, untrained_probability = _evaluate_head(
        backend,
        built,
        hardware_validation_angles,
        initial,
        head,
    )
    full_initial_features, full_initial_probability = _evaluate_head(
        backend,
        built,
        full_validation_angles,
        initial,
        head,
    )
    result: dict[str, Any] = {
        "n_qubits": q,
        "seed": seed,
        "variant": variant,
        "spec": MBRunSpec(q, seed=seed).to_dict(),
        "quantum_parameter_count": len(initial),
        "head_parameter_count": int(
            head.classifier.coef_.size + head.classifier.intercept_.size
        ),
        "state_circuit_depth": int(built.state_circuit.depth()),
        "state_circuit_gate_counts": {
            name: int(count)
            for name, count in built.state_circuit.count_ops().items()
        },
        "two_qubit_gate_count": int(
            built.state_circuit.count_ops().get("cz", 0)
        ),
        "shots": "exact expectation values; not finite-shot sampling",
        "initial_parameter_sha256": _sha256_array(initial),
        "head_warm_start_feature_sha256": _sha256_array(head_features),
        "head_warm_start_indices_sha256": _sha256_array(
            state["head_indices"]
        ),
        "optimizer_indices_sha256": _sha256_array(
            state["optimizer_indices"]
        ),
        "validation_indices_sha256": _sha256_array(
            state["hardware_validation_indices"]
        ),
        "initial_validation_metrics": _metric_record(
            full_validation_y, full_initial_probability
        ),
        "initial_hardware_subset_metrics": _metric_record(
            hardware_validation_y, untrained_probability
        ),
        "initial_selection_validation_loss": float(
            head.loss_gradient_features(
                full_initial_features, full_validation_y
            )[0]
        ),
        "initial_hardware_subset_loss": float(
            head.loss_gradient_features(
                untrained_features, hardware_validation_y
            )[0]
        ),
        "validation_probabilities": full_initial_probability.tolist(),
        "hardware_validation_probabilities": untrained_probability.tolist(),
        "warm_start_circuit_evaluations": len(head_rows),
        "initial_validation_circuit_evaluations": (
            len(hardware_validation_rows) + len(fixed_validation_rows)
        ),
    }

    if variant != "untrained":
        optimizer = "lbfgs" if variant == "lbfgs" else "adam"
        trained = train_profiled(
            backend,
            built,
            train_angles[optimizer_rows],
            y[state["optimizer_indices"]],
            full_validation_angles,
            full_validation_y,
            head,
            initial,
            optimizer=optimizer,
            adam_steps=1 if smoke else 8,
            lbfgs_steps=1 if smoke else 4,
            batch_size=26 if smoke else 52,
            learning_rate=0.02,
            seed=seed,
            circuit_batch_size=128,
        )
        final_features, final_probability = _evaluate_head(
            backend,
            built,
            hardware_validation_angles,
            trained.best_parameters,
            head,
        )
        full_final_features, full_final_probability = _evaluate_head(
            backend,
            built,
            full_validation_angles,
            trained.best_parameters,
            head,
        )
        result.update(
            {
                "final_parameters_sha256": _sha256_array(
                    trained.final_parameters
                ),
                "best_parameters_sha256": _sha256_array(
                    trained.best_parameters
                ),
                "parameter_delta_norm": float(
                    np.linalg.norm(trained.final_parameters - initial)
                ),
                "optimizer_options": trained.optimizer_options,
                "gradient_diagnostics": trained.gradient_diagnostics,
                "training_history": trained.history,
                "training_circuit_evaluations": trained.circuit_evaluations,
                "frozen_validation_circuit_evaluations": (
                    len(hardware_validation_rows) + len(fixed_validation_rows)
                ),
                "total_exact_circuit_evaluations": (
                    len(head_rows)
                    + 2
                    * (
                        len(hardware_validation_rows)
                        + len(fixed_validation_rows)
                    )
                    + trained.circuit_evaluations
                ),
                "final_validation_metrics": _metric_record(
                    full_validation_y, full_final_probability
                ),
                "final_hardware_subset_metrics": _metric_record(
                    hardware_validation_y, final_probability
                ),
                "selection_validation_loss": float(
                    head.loss_gradient_features(
                        full_final_features, full_validation_y
                    )[0]
                ),
                "final_hardware_subset_loss": float(
                    head.loss_gradient_features(
                        final_features, hardware_validation_y
                    )[0]
                ),
                "validation_probabilities": full_final_probability.tolist(),
                "hardware_validation_probabilities": final_probability.tolist(),
            }
        )
        checkpoint = {
            "spec": MBRunSpec(q, seed=seed).to_dict(),
            "seed": seed,
            "variant": variant,
            "parameters": trained.best_parameters,
            "head": head,
            "selection_validation_indices": state[
                "selection_validation_indices"
            ],
            "hardware_validation_indices": state[
                "hardware_validation_indices"
            ],
            "preprocessing_sha256": state["manifest"][
                "input_preprocessing"
            ],
            "test_accessed": False,
            "qpu_jobs_submitted": False,
        }
    else:
        result["final_validation_metrics"] = result[
            "initial_validation_metrics"
        ]
        result["final_hardware_subset_metrics"] = result[
            "initial_hardware_subset_metrics"
        ]
        result["selection_validation_loss"] = result[
            "initial_selection_validation_loss"
        ]
        result["final_hardware_subset_loss"] = result[
            "initial_hardware_subset_loss"
        ]
        result["frozen_validation_circuit_evaluations"] = 0
        result["total_exact_circuit_evaluations"] = (
            result["warm_start_circuit_evaluations"]
            + result["initial_validation_circuit_evaluations"]
        )
        checkpoint = {
            "spec": MBRunSpec(q, seed=seed).to_dict(),
            "seed": seed,
            "variant": variant,
            "parameters": initial,
            "head": head,
            "selection_validation_indices": state[
                "selection_validation_indices"
            ],
            "hardware_validation_indices": state[
                "hardware_validation_indices"
            ],
            "preprocessing_sha256": state["manifest"][
                "input_preprocessing"
            ],
            "test_accessed": False,
            "qpu_jobs_submitted": False,
        }

    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / f"q{q}_seed{seed}_{variant}.joblib"
    _atomic_joblib(checkpoint_path, checkpoint)
    result["checkpoint_file"] = str(checkpoint_path.relative_to(run_dir))
    result["checkpoint_sha256"] = _sha256_file(checkpoint_path)
    return result


def run_study(
    *,
    run_dir: Path,
    smoke: bool,
    resume: bool,
) -> None:
    state = _prepare_run(run_dir, smoke=smoke, resume=resume)
    manifest = state["manifest"]
    results_path = run_dir / "results.json"
    results = (
        json.loads(results_path.read_text(encoding="utf-8"))
        if results_path.exists()
        else {"models": {}, "classical_controls": {}}
    )
    backend = AerSimulator(method="matrix_product_state")
    seeds = [MODEL_SEEDS[0]] if smoke else list(MODEL_SEEDS)
    completed = set(manifest.get("completed_models", []))
    for model_key in completed:
        if model_key not in results["models"]:
            raise RuntimeError(f"Manifest completion is missing result {model_key}")
    for model_key, model_result in results["models"].items():
        checkpoint_path = run_dir / model_result["checkpoint_file"]
        if not checkpoint_path.is_file() or _sha256_file(checkpoint_path) != model_result.get(
            "checkpoint_sha256"
        ):
            raise RuntimeError(f"Persisted checkpoint failed integrity: {model_key}")
        if model_key not in completed:
            completed.add(model_key)
            manifest["completed_models"] = sorted(completed)
            _atomic_json(run_dir / "manifest.json", manifest)

    for q in QUBIT_SIZES:
        q_key = f"q{q}"
        if q_key not in results["classical_controls"]:
            classical_path = run_dir / "classical" / f"q{q}_controls.joblib"
            if classical_path.exists():
                raise RuntimeError(
                    f"Unindexed classical checkpoint exists: {classical_path}"
                )
            head_indices = state["head_indices"]
            val_indices = state["selection_validation_indices"]
            control = _fit_classical_controls(
                state["train_angles"][
                    state["head_local"], :q
                ],
                state["y"][head_indices],
                state["validation_angles"][
                    state["selection_validation_local"], :q
                ],
                state["y"][val_indices],
                q=q,
                seed=MODEL_SEEDS[0],
            )
            model_dir = run_dir / "classical"
            model_dir.mkdir(exist_ok=True)
            _atomic_joblib(
                model_dir / f"q{q}_controls.joblib", control.pop("models")
            )
            results["classical_controls"][q_key] = control
            _atomic_json(results_path, results)

        for seed in seeds:
            variants = (
                ("untrained", "adam")
                if smoke and q == 8
                else (
                    ("untrained",)
                    if smoke
                    else ("untrained", "adam", "lbfgs", "adam_no_cz")
                )
            )
            for variant in variants:
                model_key = f"{q_key}_seed{seed}_{variant}"
                if model_key in completed:
                    continue
                orphan_checkpoint = (
                    run_dir / "checkpoints" / f"q{q}_seed{seed}_{variant}.joblib"
                )
                if orphan_checkpoint.exists():
                    raise RuntimeError(
                        f"Unindexed checkpoint exists: {orphan_checkpoint}"
                    )
                model_result = _run_model(
                    run_dir,
                    backend,
                    state,
                    n_qubits=q,
                    seed=seed,
                    variant=variant,
                    smoke=smoke,
                )
                results["models"][model_key] = model_result
                completed.add(model_key)
                manifest["completed_models"] = sorted(completed)
                manifest["updated_at_utc"] = datetime.now(
                    timezone.utc
                ).isoformat()
                _atomic_json(results_path, results)
                _atomic_json(run_dir / "manifest.json", manifest)

    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    selection_labels = state["y"][state["selection_validation_indices"]]
    metrics_to_summarize = (
        "balanced_accuracy",
        "macro_f1",
        "accuracy",
        "cross_entropy",
    )
    summary: dict[str, Any] = {
        "same_validation_examples_across_models_and_seeds": True,
        "validation_indices_sha256": _sha256_array(
            state["selection_validation_indices"]
        ),
        "seeds_are_repeated_fits_not_independent_validation_sets": True,
        "grouped_source_event_ids_available": state["source"].get(
            "source_group_ids_available", False
        ),
        "by_qubit_and_variant": {},
        "paired_qubit_differences": {},
    }
    for q in QUBIT_SIZES:
        for variant in ("untrained", "adam", "lbfgs", "adam_no_cz"):
            rows = [
                results["models"][f"q{q}_seed{seed}_{variant}"]
                for seed in seeds
                if f"q{q}_seed{seed}_{variant}" in results["models"]
            ]
            if not rows:
                continue
            summary["by_qubit_and_variant"][f"q{q}_{variant}"] = {
                metric: {
                    "mean": float(
                        np.mean(
                            [
                                row["final_validation_metrics"][metric]
                                for row in rows
                            ]
                        )
                    ),
                    "std_across_seeds": float(
                        np.std(
                            [
                                row["final_validation_metrics"][metric]
                                for row in rows
                            ],
                            ddof=1 if len(rows) > 1 else 0,
                        )
                    ),
                    "per_seed": [
                        {
                            "seed": row["seed"],
                            "value": row["final_validation_metrics"][metric],
                        }
                        for row in rows
                    ],
                }
                for metric in metrics_to_summarize
            }
    for low_q, high_q in ((8, 16), (8, 24), (16, 24)):
        for variant in ("untrained", "adam", "lbfgs", "adam_no_cz"):
            paired_rows = []
            for seed in seeds:
                low_key = f"q{low_q}_seed{seed}_{variant}"
                high_key = f"q{high_q}_seed{seed}_{variant}"
                if low_key in results["models"] and high_key in results["models"]:
                    low = results["models"][low_key]
                    high = results["models"][high_key]
                    paired_rows.append(
                        {
                            "seed": seed,
                            "balanced_accuracy_difference": float(
                                high["final_validation_metrics"][
                                    "balanced_accuracy"
                                ]
                                - low["final_validation_metrics"][
                                    "balanced_accuracy"
                                ]
                            ),
                            "paired_example_bootstrap": paired_bootstrap_difference(
                                selection_labels,
                                np.asarray(low["validation_probabilities"]),
                                np.asarray(high["validation_probabilities"]),
                                metric="balanced_accuracy",
                                n_resamples=500,
                                seed=seed,
                            ),
                        }
                    )
            if paired_rows:
                key = f"q{high_q}_minus_q{low_q}_{variant}"
                differences = [
                    row["balanced_accuracy_difference"]
                    for row in paired_rows
                ]
                summary["paired_qubit_differences"][key] = {
                    "mean_across_seed_differences": float(
                        np.mean(differences)
                    ),
                    "std_across_seed_differences": float(
                        np.std(differences, ddof=1)
                        if len(differences) > 1
                        else 0.0
                    ),
                    "per_seed": paired_rows,
                    "interpretation_note": (
                        "Validation examples overlap completely across seeds; "
                        "seed fits are repeated measurements, not independent samples."
                    ),
                }
    _atomic_json(run_dir / "manifest.json", manifest)
    _atomic_json(run_dir / "summary.json", summary)
    print(
        json.dumps(
            {
                "run_id": run_dir.name,
                "run_dir": str(run_dir),
                "status": "complete",
                "models": len(results["models"]),
                "test_accessed": False,
                "ibm_service_initialized": False,
                "qpu_jobs_submitted": False,
                "qpu_runtime_consumed": False,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--run-id", metavar="RUN_ID")
    args = parser.parse_args()

    if args.resume and args.run_id:
        parser.error("--resume and --run-id cannot be used together")
    if args.preflight:
        X, y, metadata = load_train_only()
        print(
            json.dumps(
                {
                    "profile": "full",
                    "source_dataset": metadata,
                    "source_train_shape": list(X.shape),
                    "source_label_counts": np.bincount(y).tolist(),
                    "estimated_local_circuit_evaluations_upper_bound": _estimate_local_circuits(
                        smoke=False,
                        seeds=len(MODEL_SEEDS),
                        head_per_class=40,
                        optimizer_per_class=20,
                        validation_per_class=5,
                    ),
                    "qpu_jobs_submitted": False,
                    "qpu_runtime_consumed": False,
                    "test_accessed": False,
                },
                indent=2,
            )
        )
        return
    if args.resume:
        if not args.resume.replace("-", "").replace("_", "").isalnum():
            parser.error("--resume must be a plain run identifier")
        run_dir = OUTPUT_ROOT / args.resume
        run_study(run_dir=run_dir, smoke=args.smoke, resume=True)
        return
    run_id = args.run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    if not run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("--run-id must be a plain run identifier")
    run_study(
        run_dir=OUTPUT_ROOT / run_id,
        smoke=args.smoke,
        resume=False,
    )


if __name__ == "__main__":
    main()
