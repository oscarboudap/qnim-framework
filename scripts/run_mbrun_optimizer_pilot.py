"""Run a reduced, TRAIN-only MB-RUN optimizer comparison on local Aer."""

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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_mbrun_local_study import (  # noqa: E402
    _atomic_json,
    _atomic_joblib,
    _input_angles,
    _sha256_array,
    _sha256_file,
    _split_train_indices,
    _stratified_indices,
)
from scripts.run_qnim_aer_scaling_study_v2 import load_train_only  # noqa: E402
from src.infrastructure.mbrun.convex_head import fit_convex_head  # noqa: E402
from src.infrastructure.mbrun.evaluation_stats import (  # noqa: E402
    classification_metrics,
    paired_bootstrap_difference,
)
from src.infrastructure.mbrun.exact_features import exact_features  # noqa: E402
from src.infrastructure.mbrun.pilot_circuit import build_pilot_circuit  # noqa: E402
from src.infrastructure.mbrun.pilot_trainer import train_pilot_circuit  # noqa: E402
from src.infrastructure.mbrun.scaling_spec import MBRunSpec  # noqa: E402

OUTPUT_ROOT = ROOT / "results" / "hardware_research" / "mbrun" / "optimizer_pilots"
QUBIT_SIZES = (8, 16, 24)
MODEL_SEEDS = (42, 43, 44)
SPLIT_SEED = 1337
SUBSET_SEED = 2025
HEAD_PER_CLASS = 8
OPTIMIZER_PER_CLASS = 8
VALIDATION_PER_CLASS = 5
ADAM_STEPS = 8
ADAM_BATCH_SIZE = 52
ADAM_LEARNING_RATE = 0.02
LBFGS_STEPS = 3
LBFGS_MAXFUN = 4
CODE_FILES = (
    "scripts/run_mbrun_optimizer_pilot.py",
    "scripts/run_mbrun_local_study.py",
    "scripts/run_qnim_aer_scaling_study_v2.py",
    "src/infrastructure/mbrun/scaling_spec.py",
    "src/infrastructure/mbrun/mbrun_circuit.py",
    "src/infrastructure/mbrun/pilot_circuit.py",
    "src/infrastructure/mbrun/observables.py",
    "src/infrastructure/mbrun/exact_features.py",
    "src/infrastructure/mbrun/convex_head.py",
    "src/infrastructure/mbrun/profiled_trainer.py",
    "src/infrastructure/mbrun/pilot_trainer.py",
    "src/infrastructure/mbrun/evaluation_stats.py",
)


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
    temporary.replace(path)


def _stratified_subset(
    labels: np.ndarray,
    candidates: np.ndarray,
    per_class: int,
    rng: np.random.Generator,
) -> np.ndarray:
    return _stratified_indices(labels, candidates, per_class, rng)


def _build_state() -> dict[str, Any]:
    X, y, source = load_train_only()
    split_train, split_validation = _split_train_indices(y)
    rng = np.random.default_rng(SUBSET_SEED)
    head_indices = _stratified_subset(
        y, split_train, HEAD_PER_CLASS, rng
    )
    remaining_train = np.setdiff1d(split_train, head_indices)
    optimizer_indices = _stratified_subset(
        y, remaining_train, OPTIMIZER_PER_CLASS, rng
    )
    hardware_indices = _stratified_subset(
        y, split_validation, VALIDATION_PER_CLASS, rng
    )
    selection_candidates = np.setdiff1d(split_validation, hardware_indices)
    selection_indices = _stratified_subset(
        y, selection_candidates, VALIDATION_PER_CLASS, rng
    )

    if np.intersect1d(head_indices, optimizer_indices).size:
        raise RuntimeError("Warm-start and optimizer TRAIN rows overlap")
    if np.intersect1d(split_train, split_validation).size:
        raise RuntimeError("Internal TRAIN and validation partitions overlap")
    if np.intersect1d(selection_indices, hardware_indices).size:
        raise RuntimeError("Selection and hardware validation rows overlap")
    if np.intersect1d(np.concatenate((head_indices, optimizer_indices)), split_validation).size:
        raise RuntimeError("Validation rows entered a training subset")

    train_angles, validation_angles, pca, scaler = _input_angles(
        X[split_train], X[split_validation]
    )
    train_local = {int(index): row for row, index in enumerate(split_train)}
    validation_local = {
        int(index): row for row, index in enumerate(split_validation)
    }
    return {
        "X": X,
        "y": y,
        "source": source,
        "fit_train_indices": split_train,
        "validation_pool_indices": split_validation,
        "head_indices": head_indices,
        "optimizer_indices": optimizer_indices,
        "selection_validation_indices": selection_indices,
        "hardware_validation_indices": hardware_indices,
        "head_local": np.asarray([train_local[int(i)] for i in head_indices]),
        "optimizer_local": np.asarray(
            [train_local[int(i)] for i in optimizer_indices]
        ),
        "selection_local": np.asarray(
            [validation_local[int(i)] for i in selection_indices]
        ),
        "hardware_local": np.asarray(
            [validation_local[int(i)] for i in hardware_indices]
        ),
        "train_angles": train_angles,
        "validation_angles": validation_angles,
        "pca": pca,
        "scaler": scaler,
    }


def _configuration() -> dict[str, Any]:
    return {
        "study": "MB-RUN optimizer pilot",
        "study_version": 1,
        "study_profile": "optimizer_pilot",
        "data_scope": "immutable TRAIN source only; deterministic stratified 80/20 split",
        "test_accessed": False,
        "ibm_service_initialized": False,
        "qpu_jobs_submitted": False,
        "qpu_runtime_consumed": False,
        "qubit_sizes": list(QUBIT_SIZES),
        "seeds": list(MODEL_SEEDS),
        "depth": 4,
        "pca_components_fit": 24,
        "encoding": "pi * tanh(StandardScaler(PCA24(x))/2)",
        "architecture": "MB-RUN, four encoding/CZ layers; only final RY/RZ layer trainable",
        "active_ansatz_layers": [3],
        "quantum_parameters_by_size": {str(q): 2 * q for q in QUBIT_SIZES},
        "warm_start_examples_per_class": HEAD_PER_CLASS,
        "optimizer_examples_per_class": OPTIMIZER_PER_CLASS,
        "selection_validation_examples_per_class": VALIDATION_PER_CLASS,
        "reserved_hardware_validation_examples_per_class": VALIDATION_PER_CLASS,
        "optimizer_settings": {
            "adam_steps_max": ADAM_STEPS,
            "adam_balanced_batch_size": ADAM_BATCH_SIZE,
            "adam_learning_rate": ADAM_LEARNING_RATE,
            "lbfgs_maxiter": LBFGS_STEPS,
            "lbfgs_maxfun": LBFGS_MAXFUN,
            "parameter_shift_gradient_variance_probe": False,
            "early_stopping": "selection-validation checkpointing; Adam patience=2 checks",
        },
        "head": "L2 multinomial LogisticRegression, C=1.0; fitted once on exact initial warm-start features and frozen",
        "variants": ["untrained", "adam", "lbfgs", "adam_no_cz"],
        "classical_controls": [
            "PCA multinomial logistic",
            "PCA RBF SVM",
            "PCA Random Fourier Features + logistic",
        ],
        "selection_and_hardware_validation_disjoint": True,
        "circuit_simulator": "AerSimulator(method='matrix_product_state'), exact expectation features",
    }


def _estimate_circuit_evaluations() -> dict[str, Any]:
    per_seed: dict[str, dict[str, int]] = {}
    total = 0
    for q in QUBIT_SIZES:
        parameters = 2 * q
        gradient_per_row = 2 * parameters + 1
        train_rows = OPTIMIZER_PER_CLASS * 13
        head_rows = HEAD_PER_CLASS * 13
        validation_rows = VALIDATION_PER_CLASS * 13
        adam_gradient = ADAM_STEPS * gradient_per_row * ADAM_BATCH_SIZE
        lbfgs_gradient = LBFGS_MAXFUN * gradient_per_row * train_rows
        adam_validation = (1 + ADAM_STEPS // 2 + 1) * validation_rows
        lbfgs_validation = (1 + LBFGS_STEPS + 1) * validation_rows
        warm_starts = 2 * head_rows
        initial_optimizer_losses = 2 * train_rows
        hardware_final = 4 * validation_rows
        reconstruction_probes = 4
        untrained_selection = validation_rows
        no_cz_training = (
            adam_gradient + adam_validation + train_rows
        )
        per_seed[str(q)] = {
            "warm_start_head_features_including_no_cz": warm_starts,
            "initial_full_optimizer_losses_shared": initial_optimizer_losses,
            "adam_gradient_circuits": adam_gradient,
            "adam_validation_and_final_selection": adam_validation,
            "adam_final_optimizer_loss": train_rows,
            "lbfgs_gradient_circuits_upper_bound": lbfgs_gradient,
            "lbfgs_validation_and_final_selection": lbfgs_validation,
            "lbfgs_final_optimizer_loss": train_rows,
            "no_cz_adam_gradient_and_validation": no_cz_training,
            "untrained_selection_validation": untrained_selection,
            "reserved_validation_after_freeze": hardware_final,
            "checkpoint_reconstruction_probes": reconstruction_probes,
            "estimated_total": (
                warm_starts
                + initial_optimizer_losses
                + adam_gradient
                + adam_validation
                + lbfgs_gradient
                + lbfgs_validation
                + no_cz_training
                + 2 * train_rows
                + untrained_selection
                + hardware_final
                + reconstruction_probes
            ),
        }
        total += per_seed[str(q)]["estimated_total"] * len(MODEL_SEEDS)
    return {
        "per_qubit_per_seed": per_seed,
        "seed_count": len(MODEL_SEEDS),
        "total_local_circuit_evaluations_upper_bound": total,
        "notes": [
            "One exact feature circuit produces all local observables for one input row.",
            "L-BFGS objective evaluations are hard-capped at maxfun; convergence may use fewer.",
            "Classical baselines do not execute quantum circuits.",
            "The budget excludes hardware shots; no IBM service or QPU jobs are used.",
        ],
    }


def _manifest_for(run_dir: Path, resume: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    state = _build_state()
    config = _configuration()
    config_hash = _sha256_json(config)
    code_hashes = {name: _sha256_file(ROOT / name) for name in CODE_FILES}
    split_names = (
        "fit_train_indices",
        "validation_pool_indices",
        "head_indices",
        "optimizer_indices",
        "selection_validation_indices",
        "hardware_validation_indices",
    )
    split_hashes = {name: _sha256_array(state[name]) for name in split_names}
    preprocessing = {
        "pca_fit_rows": int(len(state["fit_train_indices"])),
        "pca_components": 24,
        "pca_mean_sha256": _sha256_array(state["pca"].mean_),
        "pca_components_sha256": _sha256_array(state["pca"].components_),
        "scaler_mean_sha256": _sha256_array(state["scaler"].mean_),
        "scaler_scale_sha256": _sha256_array(state["scaler"].scale_),
    }
    if resume:
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("Cannot resume without a run manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, expected in (
            ("configuration_sha256", config_hash),
            ("code_sha256", code_hashes),
            ("split_sha256", split_hashes),
            ("input_preprocessing", preprocessing),
        ):
            if manifest.get(key) != expected:
                raise ValueError(f"Resume integrity mismatch: {key}")
    else:
        if run_dir.exists():
            raise FileExistsError(f"Refusing to overwrite run directory {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "run_id": run_dir.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": config,
            "configuration_sha256": config_hash,
            "source_dataset": state["source"],
            "split_sha256": split_hashes,
            "input_preprocessing": preprocessing,
            "code_sha256": code_hashes,
            "estimated_resources": _estimate_circuit_evaluations(),
            "status": "running",
            "completed_models": [],
            "test_accessed": False,
            "ibm_service_initialized": False,
            "qpu_jobs_submitted": False,
        }
        _atomic_npz(
            run_dir / "indices.npz",
            **{name: state[name] for name in split_names},
        )
        _atomic_npz(
            run_dir / "preprocessing.npz",
            pca_components=state["pca"].components_,
            pca_mean=state["pca"].mean_,
            pca_explained_variance=state["pca"].explained_variance_,
            scaler_mean=state["scaler"].mean_,
            scaler_scale=state["scaler"].scale_,
        )
        _atomic_json(run_dir / "manifest.json", manifest)
    state["manifest"] = manifest
    return state, manifest


def _classical_controls(
    state: dict[str, Any], q: int, seed: int
) -> dict[str, Any]:
    y = state["y"]
    train_rows = state["train_angles"][state["head_local"], :q]
    labels = y[state["head_indices"]]
    selection_rows = state["validation_angles"][state["selection_local"], :q]
    selection_labels = y[state["selection_validation_indices"]]
    hardware_rows = state["validation_angles"][state["hardware_local"], :q]
    hardware_labels = y[state["hardware_validation_indices"]]
    scaler = StandardScaler().fit(train_rows)
    train_scaled = scaler.transform(train_rows)
    selection_scaled = scaler.transform(selection_rows)
    hardware_scaled = scaler.transform(hardware_rows)
    logistic = LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000, random_state=seed
    ).fit(train_scaled, labels)
    svm = SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        probability=True,
        random_state=seed,
    ).fit(train_scaled, labels)
    rff = RBFSampler(
        gamma=1.0 / q,
        n_components=6 * q - 3,
        random_state=seed,
    )
    rff_train = rff.fit_transform(train_scaled)
    rff_selection = rff.transform(selection_scaled)
    rff_hardware = rff.transform(hardware_scaled)
    rff_head = LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000, random_state=seed
    ).fit(rff_train, labels)
    models = {
        "pca_scaler": scaler,
        "pca_logistic": logistic,
        "rbf_svm": svm,
        "rff": rff,
        "rff_head": rff_head,
    }
    probabilities = {
        "pca_logistic": {
            "selection": logistic.predict_proba(selection_scaled),
            "hardware": logistic.predict_proba(hardware_scaled),
        },
        "rbf_svm": {
            "selection": svm.predict_proba(selection_scaled),
            "hardware": svm.predict_proba(hardware_scaled),
        },
        "random_fourier_features": {
            "selection": rff_head.predict_proba(rff_selection),
            "hardware": rff_head.predict_proba(rff_hardware),
        },
    }
    return {
        "models": models,
        "metrics": {
            name: {
                "selection": classification_metrics(
                    selection_labels, pair["selection"]
                ),
                "reserved_validation": classification_metrics(
                    hardware_labels, pair["hardware"]
                ),
            }
            for name, pair in probabilities.items()
        },
        "selection_probabilities": {
            name: pair["selection"].tolist()
            for name, pair in probabilities.items()
        },
        "reserved_validation_probabilities": {
            name: pair["hardware"].tolist()
            for name, pair in probabilities.items()
        },
        "head_indices_sha256": _sha256_array(state["head_indices"]),
        "selection_indices_sha256": _sha256_array(
            state["selection_validation_indices"]
        ),
        "reserved_validation_indices_sha256": _sha256_array(
            state["hardware_validation_indices"]
        ),
    }


def _evaluate(
    backend: Any,
    built: Any,
    rows: np.ndarray,
    parameters: np.ndarray,
    head: Any,
) -> tuple[np.ndarray, np.ndarray]:
    features = exact_features(backend, built, rows, parameters)
    return features, head.predict_proba(features)


def _save_model(
    run_dir: Path,
    backend: Any,
    state: dict[str, Any],
    built: Any,
    *,
    q: int,
    seed: int,
    variant: str,
    initial: np.ndarray,
    head: Any,
    trained: Any | None,
    initial_optimizer_features: np.ndarray,
    optimizer_rows: np.ndarray,
    optimizer_labels: np.ndarray,
) -> dict[str, Any]:
    selection_rows = state["validation_angles"][state["selection_local"], :q]
    selection_labels = state["y"][state["selection_validation_indices"]]
    hardware_rows = state["validation_angles"][state["hardware_local"], :q]
    hardware_labels = state["y"][state["hardware_validation_indices"]]
    if trained is None:
        parameters = initial.copy()
        history: list[dict[str, Any]] = []
        training_evaluations = 0
        optimizer_options = {"training": "none"}
        gradient_norms: list[float] = []
        train_time = 0.0
        initial_train_loss = None
        final_train_loss = None
        batch_indices: list[list[int]] = []
    else:
        parameters = trained.best_parameters.copy()
        history = trained.history
        training_evaluations = trained.circuit_evaluations
        optimizer_options = trained.optimizer_options
        gradient_norms = trained.gradient_norms
        train_time = trained.elapsed_seconds
        initial_train_loss = trained.initial_train_loss
        final_train_loss = None
        batch_indices = [
            state["optimizer_indices"][row].astype(int).tolist()
            for row in getattr(trained, "batch_indices", [])
        ]
    initial_train_loss_full = float(
        head.loss_gradient_features(
            initial_optimizer_features, optimizer_labels
        )[0]
    )
    if trained is None:
        final_train_loss = initial_train_loss_full
        optimizer_loss_evaluations = 0
    else:
        optimizer_features = exact_features(
            backend, built, optimizer_rows, parameters
        )
        final_train_loss = float(
            head.loss_gradient_features(optimizer_features, optimizer_labels)[0]
        )
        optimizer_loss_evaluations = len(optimizer_rows)
    selection_features, selection_probabilities = _evaluate(
        backend, built, selection_rows, parameters, head
    )
    hardware_features, hardware_probabilities = _evaluate(
        backend, built, hardware_rows, parameters, head
    )
    final_metrics = classification_metrics(selection_labels, selection_probabilities)
    hardware_metrics = classification_metrics(hardware_labels, hardware_probabilities)
    key = f"q{q}_seed{seed}_{variant}"
    head_payload = head.to_dict()
    result: dict[str, Any] = {
        "n_qubits": q,
        "seed": seed,
        "variant": variant,
        "architecture": "pilot-final-layer",
        "active_ansatz_layers": [3],
        "quantum_parameter_count": len(parameters),
        "head_parameter_count": int(
            head.classifier.coef_.size + head.classifier.intercept_.size
        ),
        "head_sha256": _sha256_json(head_payload),
        "head_warm_start_features_sha256": _sha256_array(
            state["current_warm_features"]
        ),
        "head_warm_start_indices_sha256": _sha256_array(state["head_indices"]),
        "optimizer_indices_sha256": _sha256_array(state["optimizer_indices"]),
        "optimizer_batch_indices_sha256": _sha256_json(batch_indices),
        "selection_validation_indices_sha256": _sha256_array(
            state["selection_validation_indices"]
        ),
        "hardware_validation_indices_sha256": _sha256_array(
            state["hardware_validation_indices"]
        ),
        "initial_parameters_sha256": _sha256_array(initial),
        "final_parameters_sha256": _sha256_array(
            trained.final_parameters if trained is not None else initial
        ),
        "best_parameters_sha256": _sha256_array(parameters),
        "parameter_delta_norm": float(np.linalg.norm(parameters - initial)),
        "final_parameter_delta_norm": float(
            np.linalg.norm(
                (trained.final_parameters if trained is not None else initial)
                - initial
            )
        ),
        "spec": {
            **MBRunSpec(q, seed=seed, entanglement=variant != "adam_no_cz").to_dict(),
            "architecture": "pilot-final-layer",
            "ansatz": "L=4 re-uploading and alternating CZ; trainable RY/RZ only in layer 3",
            "n_trainable_parameters": 2 * q,
            "active_ansatz_layers": [3],
            "active_parameter_count": 2 * q,
            "readout_feature_count": 3 * (2 * q - 1),
        },
        "state_circuit_depth": int(built.state_circuit.depth()),
        "state_circuit_gate_counts": {
            name: int(count) for name, count in built.state_circuit.count_ops().items()
        },
        "two_qubit_gate_count": int(built.state_circuit.count_ops().get("cz", 0)),
        "shots": "exact expectation values during training",
        "initial_optimizer_objective_loss": initial_train_loss,
        "initial_training_loss_full_optimizer_subset": initial_train_loss_full,
        "final_training_loss_full_optimizer_subset": final_train_loss,
        "training_history": history,
        "gradient_norms": [float(value) for value in gradient_norms],
        "optimizer_options": optimizer_options,
        "training_seconds": float(train_time),
        "training_circuit_evaluations": int(training_evaluations),
        "optimizer_loss_circuit_evaluations": int(
            optimizer_loss_evaluations
        ),
        "checkpoint_reconstruction_circuit_evaluations": 1,
        "selection_validation_metrics": final_metrics,
        "final_validation_metrics": final_metrics,
        "reserved_validation_metrics": hardware_metrics,
        "validation_probabilities": selection_probabilities.tolist(),
        "hardware_validation_probabilities": hardware_probabilities.tolist(),
        "selection_feature_probe": selection_features[0].tolist(),
        "selection_input_probe": selection_rows[0].tolist(),
        "selection_feature_probe_sha256": _sha256_array(selection_features[0]),
        "training_setup_circuit_evaluations_shared": 0,
        "model_exact_circuit_evaluations": int(
            training_evaluations
            + optimizer_loss_evaluations
            + len(selection_rows)
            + len(hardware_rows)
            + 1
        ),
        "test_accessed": False,
        "qpu_jobs_submitted": False,
    }
    checkpoint = {
        "run_id": run_dir.name,
        "model_key": key,
        "spec": result["spec"],
        "architecture": "pilot-final-layer",
        "active_ansatz_layers": [3],
        "seed": seed,
        "variant": variant,
        "parameters": parameters,
        "initial_parameters": initial.copy(),
        "head": head,
        "pca": state["pca"],
        "scaler": state["scaler"],
        "indices": {
            name: state[name].copy()
            for name in (
                "fit_train_indices",
                "head_indices",
                "optimizer_indices",
                "selection_validation_indices",
                "hardware_validation_indices",
            )
        },
        "source_dataset": state["source"],
        "split_sha256": state["manifest"]["split_sha256"],
        "preprocessing_sha256": state["manifest"]["input_preprocessing"],
        "code_sha256": state["manifest"]["code_sha256"],
        "result_payload": result,
        "test_accessed": False,
        "qpu_jobs_submitted": False,
    }
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{key}.joblib"
    if checkpoint_path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {checkpoint_path}")
    _atomic_joblib(checkpoint_path, checkpoint)
    result["checkpoint_file"] = str(checkpoint_path.relative_to(run_dir))
    result["checkpoint_sha256"] = _sha256_file(checkpoint_path)
    (run_dir / "manifests").mkdir(exist_ok=True)
    _atomic_json(
        run_dir / "manifests" / f"{key}.json",
        {
            "model_key": key,
            "configuration": {
                "spec": result["spec"],
                "seed": seed,
                "variant": variant,
                "optimizer_options": optimizer_options,
            },
            "configuration_sha256": state["manifest"]["configuration_sha256"],
            "source_dataset": state["source"],
            "code_sha256": state["manifest"]["code_sha256"],
            "split_sha256": state["manifest"]["split_sha256"],
            "input_preprocessing": state["manifest"]["input_preprocessing"],
            "checkpoint_file": result["checkpoint_file"],
            "checkpoint_sha256": result["checkpoint_sha256"],
            "parameter_sha256": result["best_parameters_sha256"],
            "head_sha256": result["head_sha256"],
            "test_accessed": False,
            "qpu_jobs_submitted": False,
        },
    )
    return result


def _fit_and_save_model(
    run_dir: Path,
    backend: Any,
    state: dict[str, Any],
    *,
    q: int,
    seed: int,
    variant: str,
    built: Any,
    initial: np.ndarray,
    head: Any,
    warm_features: np.ndarray,
    initial_optimizer_features: np.ndarray,
) -> dict[str, Any]:
    train_angles = state["train_angles"][:, :q]
    optimizer_rows = train_angles[state["optimizer_local"]]
    optimizer_labels = state["y"][state["optimizer_indices"]]
    state["current_warm_features"] = warm_features
    trained = None
    if variant != "untrained":
        optimizer = "lbfgs" if variant == "lbfgs" else "adam"
        trained = train_pilot_circuit(
            backend,
            built,
            optimizer_rows,
            optimizer_labels,
            state["validation_angles"][state["selection_local"], :q],
            state["y"][state["selection_validation_indices"]],
            head,
            initial,
            optimizer=optimizer,
            seed=seed,
            adam_steps=ADAM_STEPS,
            adam_batch_size=ADAM_BATCH_SIZE,
            learning_rate=ADAM_LEARNING_RATE,
            validation_every=2,
            early_stopping_patience=2,
            lbfgs_steps=LBFGS_STEPS,
            lbfgs_maxfun=LBFGS_MAXFUN,
            circuit_batch_size=128,
        )
    result = _save_model(
        run_dir,
        backend,
        state,
        built,
        q=q,
        seed=seed,
        variant=variant,
        initial=initial,
        head=head,
        trained=trained,
        initial_optimizer_features=initial_optimizer_features,
        optimizer_rows=optimizer_rows,
        optimizer_labels=optimizer_labels,
    )
    return result


def _verify_checkpoint(
    run_dir: Path,
    model_key: str,
    model_result: dict[str, Any],
    backend: Any,
) -> None:
    path = run_dir / model_result["checkpoint_file"]
    if not path.is_file() or _sha256_file(path) != model_result["checkpoint_sha256"]:
        raise RuntimeError(f"Checkpoint integrity failure for {model_key}")
    checkpoint = joblib.load(path)
    if checkpoint.get("model_key") != model_key:
        raise RuntimeError(f"Checkpoint model identity mismatch for {model_key}")
    if checkpoint.get("test_accessed") or checkpoint.get("qpu_jobs_submitted"):
        raise RuntimeError(f"Checkpoint violates safety metadata for {model_key}")
    if _sha256_array(checkpoint["parameters"]) != model_result["best_parameters_sha256"]:
        raise RuntimeError(f"Frozen parameter hash mismatch for {model_key}")
    if (
        _sha256_array(checkpoint["initial_parameters"])
        != model_result["initial_parameters_sha256"]
    ):
        raise RuntimeError(f"Initial parameter hash mismatch for {model_key}")
    preprocessing_hashes = checkpoint["preprocessing_sha256"]
    if (
        _sha256_array(checkpoint["pca"].mean_)
        != preprocessing_hashes["pca_mean_sha256"]
        or _sha256_array(checkpoint["pca"].components_)
        != preprocessing_hashes["pca_components_sha256"]
        or _sha256_array(checkpoint["scaler"].mean_)
        != preprocessing_hashes["scaler_mean_sha256"]
        or _sha256_array(checkpoint["scaler"].scale_)
        != preprocessing_hashes["scaler_scale_sha256"]
    ):
        raise RuntimeError(f"Frozen preprocessing hash mismatch for {model_key}")
    expected_index_hashes = {
        "fit_train_indices": "fit_train_indices",
        "head_indices": "head_indices",
        "optimizer_indices": "optimizer_indices",
        "selection_validation_indices": "selection_validation_indices",
        "hardware_validation_indices": "hardware_validation_indices",
    }
    for checkpoint_name, manifest_name in expected_index_hashes.items():
        if (
            _sha256_array(checkpoint["indices"][checkpoint_name])
            != checkpoint["split_sha256"][manifest_name]
        ):
            raise RuntimeError(f"Frozen index hash mismatch for {model_key}")
    if _sha256_json(checkpoint["head"].to_dict()) != model_result["head_sha256"]:
        raise RuntimeError(f"Serialized readout mismatch for {model_key}")
    q = int(model_result["n_qubits"])
    built = build_pilot_circuit(
        MBRunSpec(
            q,
            seed=int(model_result["seed"]),
            entanglement=model_result["variant"] != "adam_no_cz",
        ),
        include_entanglement=model_result["variant"] != "adam_no_cz",
    )
    reconstructed = exact_features(
        backend,
        built,
        np.asarray(model_result["selection_input_probe"])[np.newaxis, :],
        checkpoint["parameters"],
    )[0]
    if _sha256_array(reconstructed) != model_result["selection_feature_probe_sha256"]:
        raise RuntimeError(f"Circuit reconstruction mismatch for {model_key}")
    reconstructed_probability = checkpoint["head"].predict_proba(
        reconstructed[np.newaxis, :]
    )[0]
    if not np.allclose(
        reconstructed_probability,
        np.asarray(model_result["validation_probabilities"])[0],
        rtol=0.0,
        atol=1e-14,
    ):
        raise RuntimeError(f"Readout reconstruction mismatch for {model_key}")


def _summarize(
    results: dict[str, Any], state: dict[str, Any]
) -> dict[str, Any]:
    models = results["models"]
    summary: dict[str, Any] = {
        "same_selection_examples_across_models_and_seeds": True,
        "selection_validation_indices_sha256": _sha256_array(
            state["selection_validation_indices"]
        ),
        "same_hardware_holdout_across_models_and_seeds": True,
        "hardware_validation_indices_sha256": _sha256_array(
            state["hardware_validation_indices"]
        ),
        "seeds_are_repeated_fits_not_independent_validation_sets": True,
        "source_event_ids_available": state["source"]["source_group_ids_available"],
        "by_qubit_and_variant": {},
        "classical_controls": {},
        "paired_optimizer_differences": {},
        "paired_qubit_differences": {},
    }
    metric_names = (
        "balanced_accuracy",
        "macro_f1",
        "accuracy",
        "cross_entropy",
    )
    for key, control in results["classical_controls"].items():
        summary["classical_controls"][key] = control["metrics"]
    for q in QUBIT_SIZES:
        for variant in ("untrained", "adam", "lbfgs", "adam_no_cz"):
            rows = [
                models[f"q{q}_seed{seed}_{variant}"]
                for seed in MODEL_SEEDS
                if f"q{q}_seed{seed}_{variant}" in models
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
                for metric in metric_names
            }
        for seed in MODEL_SEEDS:
            adam_key = f"q{q}_seed{seed}_adam"
            lbfgs_key = f"q{q}_seed{seed}_lbfgs"
            if adam_key in models and lbfgs_key in models:
                adam = models[adam_key]
                lbfgs = models[lbfgs_key]
                if (
                    adam["head_sha256"] != lbfgs["head_sha256"]
                    or adam["initial_parameters_sha256"]
                    != lbfgs["initial_parameters_sha256"]
                    or adam["optimizer_indices_sha256"]
                    != lbfgs["optimizer_indices_sha256"]
                    or adam["selection_validation_indices_sha256"]
                    != lbfgs["selection_validation_indices_sha256"]
                ):
                    raise RuntimeError(f"Adam/L-BFGS pairing failed for Q{q} seed {seed}")
                summary["paired_optimizer_differences"].setdefault(
                    f"q{q}_lbfgs_minus_adam", []
                ).append(
                    {
                        "seed": seed,
                        "balanced_accuracy_difference": float(
                            lbfgs["final_validation_metrics"]["balanced_accuracy"]
                            - adam["final_validation_metrics"]["balanced_accuracy"]
                        ),
                        "paired_example_bootstrap": paired_bootstrap_difference(
                            state["y"][state["selection_validation_indices"]],
                            np.asarray(adam["validation_probabilities"]),
                            np.asarray(lbfgs["validation_probabilities"]),
                            metric="balanced_accuracy",
                            n_resamples=500,
                            seed=seed,
                        ),
                    }
                )
    for low_q, high_q in ((8, 16), (8, 24), (16, 24)):
        for variant in ("adam", "lbfgs", "adam_no_cz", "untrained"):
            paired = []
            for seed in MODEL_SEEDS:
                low_key = f"q{low_q}_seed{seed}_{variant}"
                high_key = f"q{high_q}_seed{seed}_{variant}"
                if low_key in models and high_key in models:
                    low, high = models[low_key], models[high_key]
                    paired.append(
                        {
                            "seed": seed,
                            "balanced_accuracy_difference": float(
                                high["final_validation_metrics"]["balanced_accuracy"]
                                - low["final_validation_metrics"]["balanced_accuracy"]
                            ),
                            "paired_example_bootstrap": paired_bootstrap_difference(
                                state["y"][state["selection_validation_indices"]],
                                np.asarray(low["validation_probabilities"]),
                                np.asarray(high["validation_probabilities"]),
                                metric="balanced_accuracy",
                                n_resamples=500,
                                seed=seed,
                            ),
                        }
                    )
            if paired:
                summary["paired_qubit_differences"][
                    f"q{high_q}_minus_q{low_q}_{variant}"
                ] = paired
    return summary


def run_study(run_dir: Path, *, resume: bool) -> None:
    state, manifest = _manifest_for(run_dir, resume)
    results_path = run_dir / "results.json"
    results = (
        json.loads(results_path.read_text(encoding="utf-8"))
        if results_path.is_file()
        else {"models": {}, "classical_controls": {}}
    )
    backend = AerSimulator(method="matrix_product_state")
    completed = set(manifest.get("completed_models", []))
    checkpoint_dir = run_dir / "checkpoints"
    if checkpoint_dir.is_dir():
        for checkpoint_path in checkpoint_dir.glob("*.joblib"):
            checkpoint = joblib.load(checkpoint_path)
            key = checkpoint.get("model_key")
            if not isinstance(key, str):
                raise RuntimeError(f"Unrecognized checkpoint file {checkpoint_path}")
            if key not in results["models"]:
                if checkpoint.get("test_accessed") or checkpoint.get(
                    "qpu_jobs_submitted"
                ):
                    raise RuntimeError(f"Unsafe orphan checkpoint for {key}")
                recovered = checkpoint.get("result_payload")
                if not isinstance(recovered, dict):
                    raise RuntimeError(f"Cannot recover checkpoint result for {key}")
                recovered["checkpoint_file"] = str(
                    checkpoint_path.relative_to(run_dir)
                )
                recovered["checkpoint_sha256"] = _sha256_file(checkpoint_path)
                results["models"][key] = recovered
                completed.add(key)
                (run_dir / "manifests").mkdir(exist_ok=True)
                _atomic_json(
                    run_dir / "manifests" / f"{key}.json",
                    {
                        "model_key": key,
                        "configuration": {
                            "spec": recovered["spec"],
                            "seed": recovered["seed"],
                            "variant": recovered["variant"],
                            "optimizer_options": recovered[
                                "optimizer_options"
                            ],
                        },
                        "configuration_sha256": manifest[
                            "configuration_sha256"
                        ],
                        "source_dataset": manifest["source_dataset"],
                        "code_sha256": manifest["code_sha256"],
                        "split_sha256": manifest["split_sha256"],
                        "input_preprocessing": manifest["input_preprocessing"],
                        "checkpoint_file": recovered["checkpoint_file"],
                        "checkpoint_sha256": recovered["checkpoint_sha256"],
                        "parameter_sha256": recovered[
                            "best_parameters_sha256"
                        ],
                        "head_sha256": recovered["head_sha256"],
                        "test_accessed": False,
                        "qpu_jobs_submitted": False,
                    },
                )
                _atomic_json(results_path, results)
                manifest["completed_models"] = sorted(completed)
                _atomic_json(run_dir / "manifest.json", manifest)
    classical_dir = run_dir / "classical"
    if classical_dir.is_dir():
        for classical_path in classical_dir.glob("*.joblib"):
            artifact = joblib.load(classical_path)
            key = artifact.get("control_key")
            if not isinstance(key, str):
                raise RuntimeError(f"Unrecognized classical artifact {classical_path}")
            if key not in results["classical_controls"]:
                recovered = artifact.get("result_payload")
                if not isinstance(recovered, dict):
                    raise RuntimeError(f"Cannot recover classical result for {key}")
                recovered["checkpoint_file"] = str(
                    classical_path.relative_to(run_dir)
                )
                recovered["checkpoint_sha256"] = _sha256_file(classical_path)
                results["classical_controls"][key] = recovered
                _atomic_json(results_path, results)
    for key in completed:
        if key not in results["models"]:
            raise RuntimeError(f"Manifest is missing completed result {key}")
    for key, result in results["models"].items():
        _verify_checkpoint(run_dir, key, result, backend)
        completed.add(key)

    for q in QUBIT_SIZES:
        for seed in MODEL_SEEDS:
            control_key = f"q{q}_seed{seed}"
            if control_key not in results["classical_controls"]:
                controls = _classical_controls(state, q, seed)
                classical_dir = run_dir / "classical"
                classical_dir.mkdir(exist_ok=True)
                classical_path = classical_dir / f"{control_key}.joblib"
                if classical_path.exists():
                    raise RuntimeError(f"Unindexed classical artifact: {classical_path}")
                classical_models = controls.pop("models")
                _atomic_joblib(
                    classical_path,
                    {
                        "control_key": control_key,
                        "models": classical_models,
                        "result_payload": controls,
                    },
                )
                controls["checkpoint_file"] = str(classical_path.relative_to(run_dir))
                controls["checkpoint_sha256"] = _sha256_file(classical_path)
                results["classical_controls"][control_key] = controls
                _atomic_json(results_path, results)
            if all(
                f"q{q}_seed{seed}_{variant}" in completed
                for variant in ("untrained", "adam", "lbfgs", "adam_no_cz")
            ):
                continue
            initial = np.random.default_rng(seed).uniform(
                -0.15, 0.15, size=2 * q
            )
            train_angles = state["train_angles"][:, :q]
            head_rows = state["head_local"]
            optimizer_rows = state["optimizer_local"]
            optimizer_labels = state["y"][state["optimizer_indices"]]
            common_built = build_pilot_circuit(MBRunSpec(q, seed=seed))
            common_warm_features = exact_features(
                backend, common_built, train_angles[head_rows], initial
            )
            common_initial_optimizer_features = exact_features(
                backend, common_built, train_angles[optimizer_rows], initial
            )
            common_head = fit_convex_head(
                common_warm_features,
                state["y"][state["head_indices"]],
                regularization_C=1.0,
                seed=seed,
            )
            no_cz_built = build_pilot_circuit(
                MBRunSpec(q, seed=seed, entanglement=False),
                include_entanglement=False,
            )
            no_cz_warm_features = exact_features(
                backend, no_cz_built, train_angles[head_rows], initial
            )
            no_cz_initial_optimizer_features = exact_features(
                backend, no_cz_built, train_angles[optimizer_rows], initial
            )
            no_cz_head = fit_convex_head(
                no_cz_warm_features,
                state["y"][state["head_indices"]],
                regularization_C=1.0,
                seed=seed,
            )
            for variant, built, head, warm_features, initial_opt_features in (
                (
                    "untrained",
                    common_built,
                    common_head,
                    common_warm_features,
                    common_initial_optimizer_features,
                ),
                (
                    "adam",
                    common_built,
                    common_head,
                    common_warm_features,
                    common_initial_optimizer_features,
                ),
                (
                    "lbfgs",
                    common_built,
                    common_head,
                    common_warm_features,
                    common_initial_optimizer_features,
                ),
                (
                    "adam_no_cz",
                    no_cz_built,
                    no_cz_head,
                    no_cz_warm_features,
                    no_cz_initial_optimizer_features,
                ),
            ):
                key = f"q{q}_seed{seed}_{variant}"
                if key in completed:
                    continue
                checkpoint = run_dir / "checkpoints" / f"{key}.joblib"
                if checkpoint.exists():
                    raise RuntimeError(
                        f"Unindexed checkpoint exists; refusing to rerun {key}"
                    )
                model_result = _fit_and_save_model(
                    run_dir,
                    backend,
                    state,
                    q=q,
                    seed=seed,
                    variant=variant,
                    built=built,
                    initial=initial,
                    head=head,
                    warm_features=warm_features,
                    initial_optimizer_features=initial_opt_features,
                )
                _verify_checkpoint(run_dir, key, model_result, backend)
                results["models"][key] = model_result
                completed.add(key)
                manifest["completed_models"] = sorted(completed)
                manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
                _atomic_json(results_path, results)
                _atomic_json(run_dir / "manifest.json", manifest)

    for control_key, control in results["classical_controls"].items():
        path = run_dir / control["checkpoint_file"]
        if _sha256_file(path) != control["checkpoint_sha256"]:
            raise RuntimeError(f"Classical checkpoint integrity failure: {control_key}")
    summary = _summarize(results, state)
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    shared_setup = (
        len(QUBIT_SIZES)
        * len(MODEL_SEEDS)
        * (
            2 * HEAD_PER_CLASS * 13
            + 2 * OPTIMIZER_PER_CLASS * 13
        )
    )
    manifest["observed_circuit_evaluations"] = int(
        shared_setup
        + sum(
            row["model_exact_circuit_evaluations"]
            for row in results["models"].values()
        )
    )
    _atomic_json(run_dir / "summary.json", summary)
    _atomic_json(run_dir / "manifest.json", manifest)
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
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.resume and args.run_id:
        parser.error("--resume and --run-id cannot be combined")
    if args.preflight:
        _, _, source = load_train_only()
        print(
            json.dumps(
                {
                    "configuration": _configuration(),
                    "source_dataset": source,
                    "resource_estimate": _estimate_circuit_evaluations(),
                    "test_accessed": False,
                    "ibm_service_initialized": False,
                    "qpu_jobs_submitted": False,
                },
                indent=2,
            )
        )
        return
    run_id = args.resume or args.run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    if not run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("run identifier must contain only letters, digits, '-' or '_'")
    run_study(
        OUTPUT_ROOT / run_id,
        resume=bool(args.resume),
    )


if __name__ == "__main__":
    main()
