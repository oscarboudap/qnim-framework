"""Run the isolated, resumable QNIM Aer/MPS balanced-batch SPSA comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_qnim_aer_scaling_study_v2 as v2


MODEL_SIZES = (16, 20, 24)
SEEDS = (42, 43, 44)
VARIANTS = ("B", "C")
N_CLASSES = v2.N_CLASSES
READOUT_BASES = v2.READOUT_BASES
STEPS = 50
SHOTS = 128
BATCH_SIZE = 16
LEARNING_RATE = 0.01
PERTURBATION = 0.1
LEARNING_RATE_EXPONENT = 0.602
PERTURBATION_EXPONENT = 0.101
MEASUREMENT_REPEATS = {"B": 1, "C": 3}
HEAD_EXAMPLES_PER_CLASS = 40
DIAGNOSTIC_EXAMPLES_PER_CLASS = 5
DIAGNOSTIC_STEPS = (0, 10, 20, 30, 40, 50)
OUTPUT_ROOT = ROOT / "results" / "scaling_study" / "qnim_aer_spsa_bc_v1"
INDEX_AUDIT_PATH = (
    ROOT
    / "results"
    / "scaling_study"
    / "qnim_aer_scaling_study_v2"
    / "split_index_hashes_20261122.json"
)
HISTORICAL_A_RESULTS = (
    ROOT
    / "results"
    / "scaling_study"
    / "qnim_aer_scaling_study_v2"
    / "runs"
    / "20261122T144021Z_e9e7ccf2"
    / "results.json"
)
CHECKPOINT_SCHEMA = 2


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _array_sha256(values: np.ndarray | list[Any]) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _indices_sha256(values: np.ndarray | list[int]) -> str:
    return hashlib.sha256(
        np.asarray(values, dtype="<i8").tobytes()
    ).hexdigest()


def _assert_disjoint_indices(
    left: np.ndarray, right: np.ndarray, relationship: str
) -> None:
    if np.intersect1d(left, right).size:
        raise RuntimeError(f"Forbidden index overlap: {relationship}")


def _code_sha256() -> str:
    paths = (
        Path(__file__),
        Path(v2.__file__),
        ROOT / "src" / "infrastructure" / "qiskit_vqc_trainer.py",
    )
    digest = hashlib.sha256()
    for path in paths:
        relative = path.resolve().relative_to(ROOT).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_prior_split_hashes(
    split: dict[str, Any], seed: int, index_audit: dict[str, Any]
) -> None:
    record = next(
        (item for item in index_audit["seed_splits"] if item["seed"] == seed),
        None,
    )
    if record is None:
        raise RuntimeError(f"No recorded V2 split hashes for seed {seed}")
    if (
        record["train_indices_sha256"] != _indices_sha256(split["train_indices"])
        or record["validation_indices_sha256"]
        != _indices_sha256(split["validation_indices"])
    ):
        raise RuntimeError(f"V2 split indices changed for seed {seed}")


def _atomic_json(path: Path, payload: Any) -> None:
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read valid checkpoint JSON: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return value


def estimate_resources(
    *,
    n_models: int = len(MODEL_SIZES),
    n_seeds: int = len(SEEDS),
    steps: int = STEPS,
    shots: int = SHOTS,
    batch_size: int = BATCH_SIZE,
    head_examples_per_class: int = HEAD_EXAMPLES_PER_CLASS,
    diagnostic_examples_per_class: int = DIAGNOSTIC_EXAMPLES_PER_CLASS,
    diagnostic_checkpoints: int = len(DIAGNOSTIC_STEPS),
    n_classes: int = N_CLASSES,
    bases: int = len(READOUT_BASES),
) -> dict[str, Any]:
    pairs = n_models * n_seeds
    head_examples = head_examples_per_class * n_classes
    diagnostic_examples = diagnostic_examples_per_class * n_classes
    shared_setup = (head_examples + diagnostic_examples) * bases
    validation = head_examples * bases
    diagnostic_after_initial = (
        max(0, diagnostic_checkpoints - 1) * diagnostic_examples * bases
    )
    b_training = 2 * steps * batch_size * bases
    c_training = 2 * MEASUREMENT_REPEATS["C"] * steps * batch_size * bases

    b_exclusive_per_pair = b_training + validation + diagnostic_after_initial
    c_exclusive_per_pair = c_training + validation + diagnostic_after_initial
    shared_total = pairs * shared_setup
    b_total = pairs * b_exclusive_per_pair
    c_total = pairs * c_exclusive_per_pair

    shared_pubs = pairs * (bases + bases)
    b_pubs = pairs * (
        2 * steps * bases + bases + max(0, diagnostic_checkpoints - 1) * bases
    )
    c_pubs = pairs * (
        2 * MEASUREMENT_REPEATS["C"] * steps * bases
        + bases
        + max(0, diagnostic_checkpoints - 1) * bases
    )
    return {
        "model_seed_pairs": pairs,
        "shared_setup": {
            "circuit_executions": shared_total,
            "shots": shared_total * shots,
            "logical_pubs": shared_pubs,
            "includes": [
                "one shared initial MLP warm-start measurement",
                "one shared step-0 diagnostic measurement",
            ],
        },
        "B": {
            "circuit_executions": b_total,
            "shots": b_total * shots,
            "logical_pubs": b_pubs,
            "includes": ["balanced SPSA training", "steps 10-50 diagnostics", "validation"],
        },
        "C": {
            "circuit_executions": c_total,
            "shots": c_total * shots,
            "logical_pubs": c_pubs,
            "includes": [
                "three repeated SPSA loss measurements per sign",
                "steps 10-50 diagnostics",
                "validation",
            ],
        },
        "total": {
            "circuit_executions": shared_total + b_total + c_total,
            "shots": (shared_total + b_total + c_total) * shots,
            "logical_pubs": shared_pubs + b_pubs + c_pubs,
        },
        "pub_estimate_assumption": (
            "One PUB per batched example set and measurement basis; PUBs are not jobs."
        ),
    }


def _derive_simulator_seed(
    seed: int,
    n_qubits: int,
    step: int,
    stream: int,
    sign: int = 0,
    repetition: int = 0,
) -> int:
    sequence = np.random.SeedSequence(
        [seed, n_qubits, step, stream, sign, repetition, 0xBC2026]
    )
    value = int(sequence.generate_state(1, dtype=np.uint32)[0])
    return (value % (2**29 - 1)) * 4


def _balanced_batch_plan(
    train_labels: np.ndarray,
    optimization_indices: np.ndarray,
    train_global_indices: np.ndarray,
    n_parameters: int,
    seed: int,
    n_qubits: int,
    steps: int,
    batch_size: int = BATCH_SIZE,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, n_qubits, 0xBCA11]))
    class_indices = {
        class_id: optimization_indices[train_labels[optimization_indices] == class_id]
        for class_id in range(N_CLASSES)
    }
    if any(len(indices) < 2 for indices in class_indices.values()):
        raise ValueError("Balanced SPSA batches require at least two TRAIN rows per class")

    plan = []
    for step in range(1, steps + 1):
        one_per_class = np.asarray(
            [rng.choice(class_indices[class_id]) for class_id in range(N_CLASSES)],
            dtype=np.int64,
        )
        remaining = np.setdiff1d(optimization_indices, one_per_class, assume_unique=False)
        extras = rng.choice(remaining, batch_size - N_CLASSES, replace=False)
        batch = np.concatenate((one_per_class, extras)).astype(np.int64)
        batch = batch[rng.permutation(len(batch))]
        delta = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_parameters)
        plus_seeds = [
            _derive_simulator_seed(seed, n_qubits, step, 1, 0, repetition)
            for repetition in range(MEASUREMENT_REPEATS["C"])
        ]
        minus_seeds = [
            _derive_simulator_seed(seed, n_qubits, step, 1, 1, repetition)
            for repetition in range(MEASUREMENT_REPEATS["C"])
        ]
        if len(set(plus_seeds + minus_seeds)) != 2 * MEASUREMENT_REPEATS["C"]:
            raise RuntimeError("Simulator seed collision in an SPSA step")
        batch_global = train_global_indices[batch]
        plan.append(
            {
                "step": step,
                "batch_local_indices": batch.tolist(),
                "batch_global_indices": batch_global.tolist(),
                "batch_indices_sha256": _indices_sha256(batch_global),
                "batch_class_ids": train_labels[batch].astype(int).tolist(),
                "delta": delta.astype(int).tolist(),
                "delta_sha256": _canonical_sha256(delta.astype(int).tolist()),
                "positive_simulator_seeds": plus_seeds,
                "negative_simulator_seeds": minus_seeds,
            }
        )
    return plan


def _select_diagnostic_indices(
    train_labels: np.ndarray,
    head_indices: np.ndarray,
    train_global_indices: np.ndarray,
    seed: int,
    examples_per_class: int,
) -> np.ndarray:
    selected = []
    for class_id in range(N_CLASSES):
        class_rows = np.flatnonzero(train_labels == class_id)
        available = np.setdiff1d(class_rows, head_indices, assume_unique=False)
        if len(available) < examples_per_class:
            raise ValueError(
                f"Not enough non-head TRAIN examples for diagnostic class {class_id}"
            )
        rng = np.random.default_rng(seed + 70000 + class_id)
        selected.extend(
            rng.choice(available, examples_per_class, replace=False).tolist()
        )
    local_indices = np.asarray(sorted(selected), dtype=np.int64)
    global_indices = train_global_indices[local_indices]
    if np.intersect1d(local_indices, head_indices).size:
        raise RuntimeError("Diagnostic examples overlap the initial MLP warm-start")
    if not np.all(np.isin(train_labels[local_indices], np.arange(N_CLASSES))):
        raise RuntimeError("Invalid labels in the diagnostic sample")
    return local_indices


def _step_fingerprint(step: dict[str, Any]) -> str:
    payload = {key: value for key, value in step.items() if key != "record_sha256"}
    return _canonical_sha256(payload)


def _validate_step_chain(checkpoint: dict[str, Any], n_parameters: int) -> None:
    history = checkpoint["history"]
    if len(history) != checkpoint["completed_steps"]:
        raise RuntimeError("Checkpoint step count does not match its history")
    previous_hash = "0" * 64
    previous_parameters = np.asarray(
        checkpoint["initial_parameters"], dtype=np.float64
    )
    for expected_step, record in enumerate(history, start=1):
        if record.get("step") != expected_step:
            raise RuntimeError("Non-contiguous SPSA step history")
        if record.get("previous_record_sha256") != previous_hash:
            raise RuntimeError("Broken SPSA checkpoint hash chain")
        if record.get("record_sha256") != _step_fingerprint(record):
            raise RuntimeError("SPSA step record hash mismatch")
        delta = np.asarray(record["delta"], dtype=np.float64)
        if delta.shape != (n_parameters,) or not np.isin(delta, (-1.0, 1.0)).all():
            raise RuntimeError("Invalid Rademacher perturbation in checkpoint")
        if record["delta_sha256"] != _canonical_sha256(record["delta"]):
            raise RuntimeError("SPSA perturbation hash mismatch")
        if (
            len(record["batch_local_indices"]) != BATCH_SIZE
            or len(record["batch_global_indices"]) != BATCH_SIZE
            or len(record["batch_class_ids"]) != BATCH_SIZE
            or set(record["batch_class_ids"]) != set(range(N_CLASSES))
            or len(set(record["batch_local_indices"])) != BATCH_SIZE
            or record["batch_indices_sha256"]
            != _indices_sha256(record["batch_global_indices"])
        ):
            raise RuntimeError("Balanced SPSA batch failed integrity checks")
        positive = np.asarray(record["positive_losses"], dtype=np.float64)
        negative = np.asarray(record["negative_losses"], dtype=np.float64)
        repeats = record["measurement_repeats_per_sign"]
        if positive.shape != (repeats,) or negative.shape != (repeats,):
            raise RuntimeError("SPSA loss repetition count mismatch")
        if (
            len(record["positive_simulator_seeds"]) != repeats
            or len(record["negative_simulator_seeds"]) != repeats
        ):
            raise RuntimeError("SPSA simulator seed count mismatch")
        if not np.isfinite(positive).all() or not np.isfinite(negative).all():
            raise RuntimeError("Non-finite SPSA loss in checkpoint")
        if len(set(record["positive_simulator_seeds"] + record["negative_simulator_seeds"])) != 2 * repeats:
            raise RuntimeError("SPSA simulator seeds are not independent")
        mean_positive = float(positive.mean())
        mean_negative = float(negative.mean())
        if not np.isclose(mean_positive, record["positive_loss_mean"], rtol=0, atol=1e-12):
            raise RuntimeError("Positive loss mean failed integrity check")
        if not np.isclose(mean_negative, record["negative_loss_mean"], rtol=0, atol=1e-12):
            raise RuntimeError("Negative loss mean failed integrity check")
        expected_gradient = (
            (mean_positive - mean_negative) / (2 * record["c_k"]) * delta
        )
        gradient = np.asarray(record["spsa_estimate"], dtype=np.float64)
        if not np.allclose(expected_gradient, gradient, rtol=1e-12, atol=1e-12):
            raise RuntimeError("SPSA estimate failed integrity check")
        expected_parameters = previous_parameters - record["a_k"] * gradient
        parameters = np.asarray(record["parameters_after"], dtype=np.float64)
        if not np.allclose(expected_parameters, parameters, rtol=1e-12, atol=1e-12):
            raise RuntimeError("SPSA parameter update failed integrity check")
        if record["parameters_before_sha256"] != _array_sha256(previous_parameters):
            raise RuntimeError("SPSA pre-update parameter hash mismatch")
        if record["parameters_after_sha256"] != _array_sha256(parameters):
            raise RuntimeError("SPSA parameter hash mismatch")
        previous_parameters = parameters
        previous_hash = record["record_sha256"]
    current = np.asarray(checkpoint["parameters"], dtype=np.float64)
    if current.shape != (n_parameters,) or not np.isfinite(current).all():
        raise RuntimeError("Invalid current SPSA parameter vector")
    if not np.allclose(current, previous_parameters, rtol=0, atol=1e-12):
        raise RuntimeError("Current checkpoint parameters do not match its history")


def _make_shared_state(
    *,
    backend: Any,
    circuit_info: dict[str, Any],
    split: dict[str, Any],
    seed: int,
    shots: int,
    steps: int,
    batch_size: int,
    diagnostic_examples_per_class: int = DIAGNOSTIC_EXAMPLES_PER_CLASS,
    head_examples_per_class: int = HEAD_EXAMPLES_PER_CLASS,
) -> dict[str, Any]:
    q = circuit_info["n_qubits"]
    train_x = np.asarray(split["train_angles"], dtype=np.float64)[:, :q]
    train_y = np.asarray(split["train_labels"], dtype=np.int64)
    train_global = np.asarray(split["train_indices"], dtype=np.int64)
    validation_global = np.asarray(split["validation_indices"], dtype=np.int64)
    head_indices = np.asarray(split["head_indices"], dtype=np.int64)
    head_counts = np.bincount(train_y[head_indices], minlength=N_CLASSES)
    if not np.all(head_counts == head_examples_per_class):
        raise ValueError("Initial MLP warm-start is not balanced as configured")

    diagnostic_indices = _select_diagnostic_indices(
        train_y,
        head_indices,
        train_global,
        seed,
        diagnostic_examples_per_class,
    )
    warm_start_global = train_global[head_indices]
    diagnostic_global = train_global[diagnostic_indices]
    _assert_disjoint_indices(
        warm_start_global, diagnostic_global, "warm-start and diagnostic"
    )
    _assert_disjoint_indices(
        diagnostic_global, validation_global, "diagnostic and validation"
    )
    _assert_disjoint_indices(
        warm_start_global, validation_global, "warm-start and validation"
    )
    if len(np.unique(train_global)) != len(train_global):
        raise RuntimeError("TRAIN split contains duplicate global indices")
    if len(np.unique(validation_global)) != len(validation_global):
        raise RuntimeError("Validation split contains duplicate global indices")

    optimization_indices = np.setdiff1d(
        np.arange(len(train_y), dtype=np.int64),
        diagnostic_indices,
        assume_unique=False,
    )
    plan = _balanced_batch_plan(
        train_y,
        optimization_indices,
        train_global,
        circuit_info["n_quantum_parameters"],
        seed,
        q,
        steps,
        batch_size,
    )
    for entry in plan:
        batch_local = np.asarray(entry["batch_local_indices"], dtype=np.int64)
        batch_global = np.asarray(entry["batch_global_indices"], dtype=np.int64)
        _assert_disjoint_indices(
            batch_local, diagnostic_indices, "diagnostic and SPSA batch-local"
        )
        _assert_disjoint_indices(
            batch_global, diagnostic_global, "diagnostic and SPSA batch"
        )
        _assert_disjoint_indices(
            batch_global, validation_global, "validation and SPSA batch"
        )
        if not np.array_equal(train_global[batch_local], batch_global):
            raise RuntimeError("SPSA batch indices do not map to the TRAIN split")
        if len(batch_local) != batch_size:
            raise RuntimeError("Balanced SPSA batch has an unexpected size")
        if len(set(entry["batch_class_ids"])) < N_CLASSES:
            raise RuntimeError("Balanced SPSA batch omitted a class")

    initial_parameters = np.random.default_rng(seed + 1000).normal(
        0.0, 0.05, circuit_info["n_quantum_parameters"]
    )
    warm_seed = seed + 80000
    warm_features = v2._simulate_readout(
        backend, circuit_info, train_x[head_indices], initial_parameters, shots, warm_seed
    )
    head = v2._fit_head(
        warm_features,
        train_y[head_indices],
        circuit_info["hidden_size"],
        seed + 90000,
    )
    head_arrays = [np.asarray(part, dtype=np.float64) for part in head]
    head_hash = _canonical_sha256([_array_sha256(part) for part in head_arrays])
    diagnostic_seeds = {
        str(step): _derive_simulator_seed(seed, q, step, 3)
        for step in DIAGNOSTIC_STEPS
    }

    validation_x = np.asarray(split["validation_angles"], dtype=np.float64)[:, :q]
    validation_y = np.asarray(split["validation_labels"], dtype=np.int64)
    validation_seed = _derive_simulator_seed(seed, q, 0, 4)
    diagnostic0_features = v2._simulate_readout(
        backend,
        circuit_info,
        train_x[diagnostic_indices],
        initial_parameters,
        shots,
        diagnostic_seeds["0"],
    )
    initial_head = tuple(head_arrays)
    diagnostic0 = {
        "step": 0,
        "loss": float(
            -np.log(
                np.clip(
                    v2._head_probabilities(diagnostic0_features, initial_head)[
                        np.arange(len(diagnostic_indices)),
                        train_y[diagnostic_indices],
                    ],
                    1e-12,
                    1.0,
                )
            ).mean()
        ),
        "balanced_accuracy": float(
            v2.balanced_accuracy_score(
                train_y[diagnostic_indices],
                v2._head_probabilities(
                    diagnostic0_features, initial_head
                ).argmax(axis=1),
            )
        ),
        "global_indices": diagnostic_global.tolist(),
        "indices_sha256": _indices_sha256(diagnostic_global),
        "shots": shots,
        "bases": list(READOUT_BASES),
        "simulator_seed": diagnostic_seeds["0"],
        "head_sha256": head_hash,
        "parameters_sha256": _array_sha256(initial_parameters),
        "unperturbed": True,
        "measurement_reused_between_B_and_C": True,
    }

    shared = {
        "schema_version": CHECKPOINT_SCHEMA,
        "model": f"Q{q}_PCA{q}",
        "seed": seed,
        "common_configuration": {
            "steps": steps,
            "shots": shots,
            "batch_size": batch_size,
            "learning_rate": LEARNING_RATE,
            "perturbation": PERTURBATION,
            "learning_rate_exponent": LEARNING_RATE_EXPONENT,
            "perturbation_exponent": PERTURBATION_EXPONENT,
            "readout_bases": list(READOUT_BASES),
            "head_examples_per_class": head_examples_per_class,
            "diagnostic_examples_per_class": diagnostic_examples_per_class,
            "diagnostic_steps": list(DIAGNOSTIC_STEPS),
        },
        "train_indices": train_global.tolist(),
        "validation_indices": validation_global.tolist(),
        "train_indices_sha256": _indices_sha256(train_global),
        "validation_indices_sha256": _indices_sha256(validation_global),
        "head_indices": warm_start_global.tolist(),
        "head_indices_sha256": _indices_sha256(warm_start_global),
        "warm_start_indices": warm_start_global.tolist(),
        "warm_start_indices_sha256": _indices_sha256(warm_start_global),
        "diagnostic_indices": diagnostic_global.tolist(),
        "diagnostic_indices_sha256": _indices_sha256(diagnostic_global),
        "head_parameters": [part.tolist() for part in head_arrays],
        "head_parameters_sha256": head_hash,
        "warm_start_simulator_seed": warm_seed,
        "initial_quantum_parameters": initial_parameters.tolist(),
        "initial_quantum_parameters_sha256": _array_sha256(initial_parameters),
        "step_plan": plan,
        "step_plan_sha256": _canonical_sha256(plan),
        "diagnostic_simulator_seeds": diagnostic_seeds,
        "validation_simulator_seed": validation_seed,
        "diagnostic_step_0": diagnostic0,
        "warm_start_circuit_executions": len(head_indices) * len(READOUT_BASES),
        "shared_step_0_diagnostic_circuit_executions": (
            len(diagnostic_indices) * len(READOUT_BASES)
        ),
        "head_warm_start_examples": len(head_indices),
        "diagnostic_examples": len(diagnostic_indices),
    }
    shared["shared_state_sha256"] = _canonical_sha256(shared)
    return shared


def _validate_shared_state(
    shared: dict[str, Any],
    *,
    expected_model: str,
    expected_seed: int,
    expected_configuration: dict[str, Any],
) -> None:
    stored_hash = shared.get("shared_state_sha256")
    body = {key: value for key, value in shared.items() if key != "shared_state_sha256"}
    if stored_hash != _canonical_sha256(body):
        raise RuntimeError("Shared B/C state hash mismatch")
    if shared.get("model") != expected_model or shared.get("seed") != expected_seed:
        raise RuntimeError("Shared B/C state belongs to another model or seed")
    if shared.get("common_configuration") != expected_configuration:
        raise RuntimeError("Shared B/C optimizer configuration mismatch")
    if shared.get("step_plan_sha256") != _canonical_sha256(shared["step_plan"]):
        raise RuntimeError("Shared SPSA plan hash mismatch")

    train_indices = np.asarray(shared["train_indices"], dtype=np.int64)
    validation_indices = np.asarray(shared["validation_indices"], dtype=np.int64)
    warm_start_indices = np.asarray(shared["warm_start_indices"], dtype=np.int64)
    head_indices = np.asarray(shared["head_indices"], dtype=np.int64)
    diagnostic_indices = np.asarray(shared["diagnostic_indices"], dtype=np.int64)
    for key, indices in (
        ("train_indices_sha256", train_indices),
        ("validation_indices_sha256", validation_indices),
        ("warm_start_indices_sha256", warm_start_indices),
        ("head_indices_sha256", head_indices),
        ("diagnostic_indices_sha256", diagnostic_indices),
    ):
        if shared[key] != _indices_sha256(indices):
            raise RuntimeError(f"Shared {key} integrity check failed")
    if not np.array_equal(warm_start_indices, head_indices):
        raise RuntimeError("Warm-start indices differ from the MLP head indices")
    if len(np.unique(train_indices)) != len(train_indices):
        raise RuntimeError("TRAIN split contains duplicate global indices")
    if len(np.unique(validation_indices)) != len(validation_indices):
        raise RuntimeError("Validation split contains duplicate global indices")
    _assert_disjoint_indices(
        train_indices, validation_indices, "TRAIN and validation"
    )
    _assert_disjoint_indices(
        warm_start_indices, diagnostic_indices, "warm-start and diagnostic"
    )
    _assert_disjoint_indices(
        diagnostic_indices, validation_indices, "diagnostic and validation"
    )
    _assert_disjoint_indices(
        warm_start_indices, validation_indices, "warm-start and validation"
    )
    configuration = shared["common_configuration"]
    if warm_start_indices.size != (
        configuration["head_examples_per_class"] * N_CLASSES
    ):
        raise RuntimeError("Warm-start index count differs from configuration")
    if diagnostic_indices.size != (
        configuration["diagnostic_examples_per_class"] * N_CLASSES
    ):
        raise RuntimeError("Diagnostic index count differs from configuration")
    if not np.isin(warm_start_indices, train_indices).all():
        raise RuntimeError("Warm-start indices are not contained in TRAIN")
    if not np.isin(diagnostic_indices, train_indices).all():
        raise RuntimeError("Diagnostic indices are not contained in TRAIN")
    for entry in shared["step_plan"]:
        batch_local = np.asarray(entry["batch_local_indices"], dtype=np.int64)
        batch_global = np.asarray(entry["batch_global_indices"], dtype=np.int64)
        _assert_disjoint_indices(
            diagnostic_indices, batch_global, "diagnostic and SPSA batch"
        )
        _assert_disjoint_indices(
            validation_indices, batch_global, "validation and SPSA batch"
        )
        if (
            batch_global.size != batch_local.size
            or entry["batch_indices_sha256"] != _indices_sha256(batch_global)
            or len(np.unique(batch_global)) != batch_global.size
            or np.any(batch_local < 0)
            or np.any(batch_local >= train_indices.size)
            or not np.array_equal(train_indices[batch_local], batch_global)
        ):
            raise RuntimeError("Shared SPSA batch index integrity check failed")

    diagnostic = shared["diagnostic_step_0"]
    if diagnostic["indices_sha256"] != shared["diagnostic_indices_sha256"]:
        raise RuntimeError("Initial diagnostic indices hash mismatch")
    if diagnostic["head_sha256"] != shared["head_parameters_sha256"]:
        raise RuntimeError("Initial diagnostic head hash mismatch")
    if not diagnostic["unperturbed"]:
        raise RuntimeError("Initial diagnostic was not measured at unperturbed parameters")


def _initial_checkpoint(
    *,
    variant: str,
    shared: dict[str, Any],
    fingerprint: str,
) -> dict[str, Any]:
    initial_parameters = shared["initial_quantum_parameters"]
    return {
        "schema_version": CHECKPOINT_SCHEMA,
        "variant": variant,
        "model": shared["model"],
        "seed": shared["seed"],
        "fingerprint": fingerprint,
        "shared_state_sha256": shared["shared_state_sha256"],
        "initial_parameters": initial_parameters,
        "initial_parameters_sha256": shared["initial_quantum_parameters_sha256"],
        "parameters": initial_parameters,
        "completed_steps": 0,
        "history": [],
        "diagnostics": [shared["diagnostic_step_0"]],
        "status": "running",
    }


def _validate_checkpoint(
    checkpoint: dict[str, Any], *, variant: str, shared: dict[str, Any], fingerprint: str
) -> None:
    if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA:
        raise RuntimeError("Unsupported SPSA checkpoint schema")
    if checkpoint.get("variant") != variant:
        raise RuntimeError("Checkpoint belongs to another optimizer variant")
    if checkpoint.get("shared_state_sha256") != shared["shared_state_sha256"]:
        raise RuntimeError("Checkpoint shared-state hash mismatch")
    if checkpoint.get("fingerprint") != fingerprint:
        raise RuntimeError("Checkpoint config/code fingerprint mismatch")
    if checkpoint.get("diagnostics", [None])[0] != shared["diagnostic_step_0"]:
        raise RuntimeError("Checkpoint step-0 diagnostic mismatch")
    n_parameters = len(shared["initial_quantum_parameters"])
    _validate_step_chain(checkpoint, n_parameters)
    diagnostic_steps = tuple(shared["common_configuration"]["diagnostic_steps"])
    expected_diagnostics = [0] + [
        step
        for step in diagnostic_steps[1:]
        if step <= checkpoint["completed_steps"]
    ]
    diagnostics = checkpoint["diagnostics"]
    if [item["step"] for item in diagnostics] != expected_diagnostics:
        raise RuntimeError("Checkpoint diagnostic sequence is incomplete or invalid")
    for item in diagnostics:
        if (
            item.get("indices_sha256") != shared["diagnostic_indices_sha256"]
            or item.get("global_indices") != shared["diagnostic_indices"]
            or item.get("shots") != shared["common_configuration"]["shots"]
            or item.get("bases") != list(READOUT_BASES)
            or item.get("head_sha256") != shared["head_parameters_sha256"]
            or item.get("unperturbed") is not True
        ):
            raise RuntimeError("Checkpoint fixed TRAIN diagnostic failed integrity checks")
    for record in checkpoint["history"]:
        if record.get("variant") != variant:
            raise RuntimeError("SPSA history contains a different optimizer variant")
        if record.get("measurement_repeats_per_sign") != MEASUREMENT_REPEATS[variant]:
            raise RuntimeError("SPSA history has the wrong measurement repeat count")


def _loss_for_batch(
    backend: Any,
    circuit_info: dict[str, Any],
    train_x: np.ndarray,
    train_y: np.ndarray,
    batch: np.ndarray,
    parameters: np.ndarray,
    head: tuple[np.ndarray, ...],
    shots: int,
    simulator_seed: int,
) -> float:
    features = v2._simulate_readout(
        backend, circuit_info, train_x[batch], parameters, shots, simulator_seed
    )
    probabilities = v2._head_probabilities(features, head)
    loss = float(
        -np.log(
            np.clip(
                probabilities[np.arange(len(batch)), train_y[batch]],
                1e-12,
                1.0,
            )
        ).mean()
    )
    if not np.isfinite(loss):
        raise FloatingPointError("Non-finite SPSA objective")
    return loss


def _diagnostic_record(
    *,
    step: int,
    parameters: np.ndarray,
    backend: Any,
    circuit_info: dict[str, Any],
    train_x: np.ndarray,
    train_y: np.ndarray,
    diagnostic_indices: np.ndarray,
    head: tuple[np.ndarray, ...],
    head_hash: str,
    shots: int,
    simulator_seed: int,
) -> dict[str, Any]:
    features = v2._simulate_readout(
        backend,
        circuit_info,
        train_x[diagnostic_indices],
        parameters,
        shots,
        simulator_seed,
    )
    probabilities = v2._head_probabilities(features, head)
    labels = train_y[diagnostic_indices]
    loss = float(
        -np.log(
            np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
        ).mean()
    )
    if not np.isfinite(loss):
        raise FloatingPointError("Non-finite fixed TRAIN diagnostic loss")
    return {
        "step": step,
        "loss": loss,
        "balanced_accuracy": float(v2.balanced_accuracy_score(labels, probabilities.argmax(axis=1))),
        "global_indices": None,
        "shots": shots,
        "bases": list(READOUT_BASES),
        "simulator_seed": simulator_seed,
        "head_sha256": head_hash,
        "parameters_sha256": _array_sha256(parameters),
        "unperturbed": True,
        "measurement_reused_between_B_and_C": False,
    }


def _make_step_record(
    *,
    variant: str,
    plan: dict[str, Any],
    plus_losses: list[float],
    minus_losses: list[float],
    repeats: int,
    a_k: float,
    c_k: float,
    parameters_before: np.ndarray,
    previous_record_sha256: str,
) -> tuple[dict[str, Any], np.ndarray]:
    delta = np.asarray(plan["delta"], dtype=np.float64)
    mean_positive = float(np.mean(plus_losses))
    mean_negative = float(np.mean(minus_losses))
    estimate = ((mean_positive - mean_negative) / (2.0 * c_k)) * delta
    update = -a_k * estimate
    parameters_after = parameters_before + update
    if not np.isfinite(estimate).all() or not np.isfinite(parameters_after).all():
        raise FloatingPointError("Non-finite SPSA estimate or parameter update")
    record = {
        "variant": variant,
        "step": plan["step"],
        "batch_local_indices": plan["batch_local_indices"],
        "batch_global_indices": plan["batch_global_indices"],
        "batch_indices_sha256": plan["batch_indices_sha256"],
        "batch_class_ids": plan["batch_class_ids"],
        "delta": plan["delta"],
        "delta_sha256": plan["delta_sha256"],
        "positive_simulator_seeds": plan["positive_simulator_seeds"][:repeats],
        "negative_simulator_seeds": plan["negative_simulator_seeds"][:repeats],
        "positive_losses": [float(value) for value in plus_losses],
        "negative_losses": [float(value) for value in minus_losses],
        "positive_loss_mean": mean_positive,
        "negative_loss_mean": mean_negative,
        "measurement_repeats_per_sign": repeats,
        "a_k": float(a_k),
        "c_k": float(c_k),
        "spsa_estimate": estimate.tolist(),
        "update": update.tolist(),
        "update_norm": float(np.linalg.norm(update)),
        "parameters_before_sha256": _array_sha256(parameters_before),
        "parameters_after": parameters_after.tolist(),
        "parameters_after_sha256": _array_sha256(parameters_after),
        "previous_record_sha256": previous_record_sha256,
    }
    record["record_sha256"] = _step_fingerprint(record)
    return record, parameters_after


def _run_variant(
    *,
    variant: str,
    backend: Any,
    circuit_info: dict[str, Any],
    split: dict[str, Any],
    shared: dict[str, Any],
    checkpoint_path: Path,
    fingerprint: str,
    shots: int,
    steps: int,
) -> dict[str, Any]:
    _validate_shared_state(
        shared,
        expected_model=f"Q{circuit_info['n_qubits']}_PCA{circuit_info['n_qubits']}",
        expected_seed=shared["seed"],
        expected_configuration=shared["common_configuration"],
    )
    if checkpoint_path.exists():
        checkpoint = _read_json(checkpoint_path)
        _validate_checkpoint(
            checkpoint, variant=variant, shared=shared, fingerprint=fingerprint
        )
    else:
        checkpoint = _initial_checkpoint(
            variant=variant, shared=shared, fingerprint=fingerprint
        )
        _atomic_json(checkpoint_path, checkpoint)

    q = circuit_info["n_qubits"]
    train_x = np.asarray(split["train_angles"], dtype=np.float64)[:, :q]
    train_y = np.asarray(split["train_labels"], dtype=np.int64)
    validation_x = np.asarray(split["validation_angles"], dtype=np.float64)[:, :q]
    validation_y = np.asarray(split["validation_labels"], dtype=np.int64)
    train_global = np.asarray(split["train_indices"], dtype=np.int64)
    diagnostic_global = np.asarray(shared["diagnostic_indices"], dtype=np.int64)
    diagnostic_local = np.searchsorted(train_global, diagnostic_global)
    head = tuple(
        np.asarray(part, dtype=np.float64) for part in shared["head_parameters"]
    )
    parameters = np.asarray(checkpoint["parameters"], dtype=np.float64)
    repeats = MEASUREMENT_REPEATS[variant]
    diagnostic_steps = tuple(shared["common_configuration"]["diagnostic_steps"])

    while checkpoint["completed_steps"] < steps:
        plan = shared["step_plan"][checkpoint["completed_steps"]]
        step = plan["step"]
        batch = np.asarray(plan["batch_local_indices"], dtype=np.int64)
        delta = np.asarray(plan["delta"], dtype=np.float64)
        c_k = PERTURBATION / step**PERTURBATION_EXPONENT
        a_k = LEARNING_RATE / step**LEARNING_RATE_EXPONENT
        plus_losses = [
            _loss_for_batch(
                backend,
                circuit_info,
                train_x,
                train_y,
                batch,
                parameters + c_k * delta,
                head,
                shots,
                simulator_seed,
            )
            for simulator_seed in plan["positive_simulator_seeds"][:repeats]
        ]
        minus_losses = [
            _loss_for_batch(
                backend,
                circuit_info,
                train_x,
                train_y,
                batch,
                parameters - c_k * delta,
                head,
                shots,
                simulator_seed,
            )
            for simulator_seed in plan["negative_simulator_seeds"][:repeats]
        ]
        previous_hash = (
            checkpoint["history"][-1]["record_sha256"]
            if checkpoint["history"]
            else "0" * 64
        )
        record, parameters = _make_step_record(
            variant=variant,
            plan=plan,
            plus_losses=plus_losses,
            minus_losses=minus_losses,
            repeats=repeats,
            a_k=a_k,
            c_k=c_k,
            parameters_before=parameters,
            previous_record_sha256=previous_hash,
        )
        checkpoint["history"].append(record)
        checkpoint["parameters"] = parameters.tolist()
        checkpoint["completed_steps"] = step
        if step in diagnostic_steps[1:]:
            diagnostic = _diagnostic_record(
                step=step,
                parameters=parameters,
                backend=backend,
                circuit_info=circuit_info,
                train_x=train_x,
                train_y=train_y,
                diagnostic_indices=diagnostic_local,
                head=head,
                head_hash=shared["head_parameters_sha256"],
                shots=shots,
                simulator_seed=shared["diagnostic_simulator_seeds"][str(step)],
            )
            diagnostic["global_indices"] = diagnostic_global.tolist()
            diagnostic["indices_sha256"] = shared["diagnostic_indices_sha256"]
            checkpoint["diagnostics"].append(diagnostic)
        _validate_step_chain(checkpoint, len(parameters))
        _atomic_json(checkpoint_path, checkpoint)

    if checkpoint.get("status") != "completed":
        probabilities = v2._head_probabilities(
            v2._simulate_readout(
                backend,
                circuit_info,
                validation_x,
                parameters,
                shots,
                shared["validation_simulator_seed"],
            ),
            head,
        )
        validation = v2._metrics(validation_y, probabilities)
        actual_diagnostic_steps = [record["step"] for record in checkpoint["diagnostics"]]
        if actual_diagnostic_steps != list(diagnostic_steps):
            raise RuntimeError("Fixed TRAIN diagnostic checkpoints are incomplete")
        for record in checkpoint["diagnostics"]:
            if (
                record["indices_sha256"] != shared["diagnostic_indices_sha256"]
                or record["global_indices"] != shared["diagnostic_indices"]
                or record["shots"] != shots
                or record["bases"] != list(READOUT_BASES)
                or record["head_sha256"] != shared["head_parameters_sha256"]
                or not record["unperturbed"]
            ):
                raise RuntimeError("Fixed TRAIN diagnostic protocol changed")
        checkpoint["validation"] = validation
        checkpoint["final_parameters_sha256"] = _array_sha256(parameters)
        checkpoint["validation_global_indices"] = shared["validation_indices"]
        checkpoint["validation_indices_sha256"] = shared[
            "validation_indices_sha256"
        ]
        checkpoint["local_circuit_executions"] = (
            2 * repeats * steps * BATCH_SIZE * len(READOUT_BASES)
            + (len(diagnostic_steps) - 1)
            * len(diagnostic_local)
            * len(READOUT_BASES)
            + len(validation_x) * len(READOUT_BASES)
        )
        checkpoint["local_shots"] = checkpoint["local_circuit_executions"] * shots
        checkpoint["logical_pubs"] = (
            2 * repeats * steps * len(READOUT_BASES)
            + (len(diagnostic_steps) - 1) * len(READOUT_BASES)
            + len(READOUT_BASES)
        )
        checkpoint["status"] = "completed"
        _atomic_json(checkpoint_path, checkpoint)
    _validate_checkpoint(
        checkpoint, variant=variant, shared=shared, fingerprint=fingerprint
    )
    try:
        checkpoint_display_path = str(checkpoint_path.relative_to(ROOT))
    except ValueError:
        checkpoint_display_path = str(checkpoint_path)
    return {
        "variant": variant,
        "model": checkpoint["model"],
        "seed": checkpoint["seed"],
        "status": checkpoint["status"],
        "steps_completed": checkpoint["completed_steps"],
        "split_indices_sha256": {
            "train": shared["train_indices_sha256"],
            "validation": shared["validation_indices_sha256"],
        },
        "head_indices_sha256": shared["head_indices_sha256"],
        "warm_start_indices_sha256": shared["warm_start_indices_sha256"],
        "diagnostic_indices_sha256": shared["diagnostic_indices_sha256"],
        "initial_parameters_sha256": shared["initial_quantum_parameters_sha256"],
        "head_parameters_sha256": shared["head_parameters_sha256"],
        "final_parameters_sha256": checkpoint["final_parameters_sha256"],
        "validation": checkpoint["validation"],
        "diagnostic_loss_by_step": [
            {"step": item["step"], "loss": item["loss"]}
            for item in checkpoint["diagnostics"]
        ],
        "local_circuit_executions": checkpoint["local_circuit_executions"],
        "local_shots": checkpoint["local_shots"],
        "logical_pubs": checkpoint["logical_pubs"],
        "checkpoint_path": checkpoint_display_path,
        "configuration_sha256": fingerprint,
    }


def _shared_for_pair(
    *,
    backend: Any,
    circuit_info: dict[str, Any],
    split: dict[str, Any],
    seed: int,
    shots: int,
    steps: int,
    batch_size: int,
    path: Path,
) -> dict[str, Any]:
    q = circuit_info["n_qubits"]
    expected_configuration = {
        "steps": steps,
        "shots": shots,
        "batch_size": batch_size,
        "learning_rate": LEARNING_RATE,
        "perturbation": PERTURBATION,
        "learning_rate_exponent": LEARNING_RATE_EXPONENT,
        "perturbation_exponent": PERTURBATION_EXPONENT,
        "readout_bases": list(READOUT_BASES),
        "head_examples_per_class": HEAD_EXAMPLES_PER_CLASS,
        "diagnostic_examples_per_class": DIAGNOSTIC_EXAMPLES_PER_CLASS,
        "diagnostic_steps": list(DIAGNOSTIC_STEPS),
    }
    model = f"Q{q}_PCA{q}"
    if path.exists():
        shared = _read_json(path)
        _validate_shared_state(
            shared,
            expected_model=model,
            expected_seed=seed,
            expected_configuration=expected_configuration,
        )
        if shared["train_indices_sha256"] != _indices_sha256(split["train_indices"]):
            raise RuntimeError("Stored shared TRAIN split does not match current split")
        if shared["validation_indices_sha256"] != _indices_sha256(
            split["validation_indices"]
        ):
            raise RuntimeError("Stored shared validation split does not match current split")
        if shared["head_indices_sha256"] != _indices_sha256(
            np.asarray(split["train_indices"])[np.asarray(split["head_indices"])]
        ):
            raise RuntimeError("Stored shared head indices do not match current split")
        expected_warm_start = np.asarray(split["train_indices"])[
            np.asarray(split["head_indices"])
        ]
        if (
            shared["warm_start_indices"] != expected_warm_start.tolist()
            or shared["warm_start_indices_sha256"]
            != _indices_sha256(expected_warm_start)
        ):
            raise RuntimeError("Stored warm-start indices do not match current split")
        return shared
    shared = _make_shared_state(
        backend=backend,
        circuit_info=circuit_info,
        split=split,
        seed=seed,
        shots=shots,
        steps=steps,
        batch_size=batch_size,
    )
    _atomic_json(path, shared)
    return shared


def _build_protocol(code_hash: str) -> dict[str, Any]:
    index_audit = _read_json(INDEX_AUDIT_PATH)
    if not HISTORICAL_A_RESULTS.is_file():
        raise FileNotFoundError(f"Missing historical A control results: {HISTORICAL_A_RESULTS}")
    return {
        "models": [f"Q{q}_PCA{q}" for q in MODEL_SIZES],
        "seeds": list(SEEDS),
        "variants": {
            "A": {
                "type": "historical_reference",
                "description": "V2 random batches and one SPSA loss evaluation per sign.",
                "run_id": "20261122T144021Z_e9e7ccf2",
                "results_sha256": v2._sha256_file(HISTORICAL_A_RESULTS),
                "limitations": [
                    "Per-step batch indices, perturbations, and separate positive/negative losses were not saved.",
                    "The initial classical head parameters were not persisted.",
                    "No fixed unperturbed TRAIN diagnostic curve was recorded.",
                ],
            },
            "B": {
                "description": "Balanced 16-example batches, one per class plus three random extras; one evaluation per sign."
            },
            "C": {
                "description": (
                    "Same batch and Rademacher perturbation as B; three independent "
                    "simulator seeds per sign, averaged separately before one update."
                )
            },
        },
        "steps": STEPS,
        "shots": SHOTS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "perturbation": PERTURBATION,
        "learning_rate_exponent": LEARNING_RATE_EXPONENT,
        "perturbation_exponent": PERTURBATION_EXPONENT,
        "head_examples_per_class": HEAD_EXAMPLES_PER_CLASS,
        "diagnostic_examples_per_class": DIAGNOSTIC_EXAMPLES_PER_CLASS,
        "diagnostic_steps": list(DIAGNOSTIC_STEPS),
        "readout_bases": list(READOUT_BASES),
        "architecture": "V2 three-layer re-uploading, linear CX, XYZ singles and neighbor correlations",
        "code_sha256": code_hash,
        "index_audit_sha256": v2._sha256_file(INDEX_AUDIT_PATH),
        "index_audit_dataset_manifest_sha256": index_audit[
            "dataset_manifest_sha256"
        ],
    }


def run_full(*, resume_id: str | None = None) -> Path:
    code_hash = _code_sha256()
    protocol = _build_protocol(code_hash)
    protocol_hash = _canonical_sha256(protocol)
    estimate = estimate_resources()
    if resume_id is None:
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + uuid.uuid4().hex[:8]
        )
        run_dir = OUTPUT_ROOT / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest_path = run_dir / "run_manifest.json"
        X, y, integrity = v2.load_train_only()
        if integrity["dataset_manifest_sha256"] != protocol[
            "index_audit_dataset_manifest_sha256"
        ]:
            raise RuntimeError("TRAIN manifest differs from the split-index audit")
        manifest = {
            "run_id": run_id,
            "status": "running",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol,
            "protocol_sha256": protocol_hash,
            "resource_estimate": estimate,
            "integrity": integrity,
            "test_accessed": False,
            "ibm_jobs_submitted": False,
            "source_group_ids_available": False,
        }
        _atomic_json(manifest_path, manifest)
    else:
        run_id = resume_id
        run_dir = OUTPUT_ROOT / "runs" / run_id
        manifest_path = run_dir / "run_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No resumable B/C run {run_id}")
        manifest = _read_json(manifest_path)
        if manifest.get("protocol_sha256") != protocol_hash:
            raise RuntimeError("Resume blocked: protocol or source-code hash changed")
        if manifest.get("status") == "completed":
            raise RuntimeError("This B/C run is already complete")
        X, y, integrity = v2.load_train_only()
        if manifest.get("integrity") != integrity:
            raise RuntimeError("Resume blocked: TRAIN integrity hashes changed")
        if integrity["dataset_manifest_sha256"] != protocol[
            "index_audit_dataset_manifest_sha256"
        ]:
            raise RuntimeError("Resume blocked: split-index audit uses another dataset")
        manifest["status"] = "running"
        manifest.pop("error", None)
        _atomic_json(manifest_path, manifest)

    result_path = run_dir / "results.json"
    results = {
        "run_id": run_id,
        "status": "running",
        "protocol_sha256": protocol_hash,
        "code_sha256": code_hash,
        "integrity": integrity,
        "resource_estimate": estimate,
        "variants": [],
        "test_accessed": False,
        "ibm_jobs_submitted": False,
    }
    if result_path.exists():
        existing = _read_json(result_path)
        if existing.get("protocol_sha256") != protocol_hash:
            raise RuntimeError("Existing incremental results have a different protocol hash")
        results["variants"] = existing.get("variants", [])
    else:
        _atomic_json(result_path, results)

    started = time.monotonic()
    try:
        circuits: dict[int, tuple[Any, dict[str, Any]]] = {}
        for q in MODEL_SIZES:
            circuits[q] = v2.build_measurement_circuits(q)
        completed_keys = {
            (row["variant"], row["model"], row["seed"])
            for row in results["variants"]
            if row.get("status") == "completed"
        }
        for seed in SEEDS:
            split = v2._prepare_split(X, y, seed)
            _validate_prior_split_hashes(
                split, seed, _read_json(INDEX_AUDIT_PATH)
            )
            for q in MODEL_SIZES:
                backend, circuit_info = circuits[q]
                pair_dir = run_dir / "checkpoints" / f"Q{q}_PCA{q}" / f"seed_{seed}"
                shared_path = pair_dir / "shared_state.json"
                shared = _shared_for_pair(
                    backend=backend,
                    circuit_info=circuit_info,
                    split=split,
                    seed=seed,
                    shots=SHOTS,
                    steps=STEPS,
                    batch_size=BATCH_SIZE,
                    path=shared_path,
                )
                for variant in VARIANTS:
                    key = (variant, f"Q{q}_PCA{q}", seed)
                    variant_dir = pair_dir / variant
                    variant_dir.mkdir(parents=True, exist_ok=True)
                    fingerprint_payload = {
                        "protocol_sha256": protocol_hash,
                        "shared_state_sha256": shared["shared_state_sha256"],
                        "variant": variant,
                        "measurement_repeats_per_sign": MEASUREMENT_REPEATS[variant],
                    }
                    fingerprint = _canonical_sha256(fingerprint_payload)
                    checkpoint_path = variant_dir / "checkpoint.json"
                    if key in completed_keys:
                        if not checkpoint_path.is_file():
                            raise RuntimeError(
                                f"Completed result lacks checkpoint: {checkpoint_path}"
                            )
                        saved_checkpoint = _read_json(checkpoint_path)
                        _validate_checkpoint(
                            saved_checkpoint,
                            variant=variant,
                            shared=shared,
                            fingerprint=fingerprint,
                        )
                        if saved_checkpoint.get("status") != "completed":
                            raise RuntimeError(
                                f"Result row points to incomplete checkpoint: {checkpoint_path}"
                            )
                        continue
                    row = _run_variant(
                        variant=variant,
                        backend=backend,
                        circuit_info=circuit_info,
                        split=split,
                        shared=shared,
                        checkpoint_path=checkpoint_path,
                        fingerprint=fingerprint,
                        shots=SHOTS,
                        steps=STEPS,
                    )
                    results["variants"] = [
                        previous
                        for previous in results["variants"]
                        if (previous["variant"], previous["model"], previous["seed"])
                        != key
                    ]
                    results["variants"].append(row)
                    results["variants"].sort(
                        key=lambda item: (
                            MODEL_SIZES.index(int(item["model"].split("_")[0][1:])),
                            item["seed"],
                            item["variant"],
                        )
                    )
                    results["status"] = "running"
                    _atomic_json(result_path, results)
                    completed_keys.add(key)
                    print(
                        f"completed {variant} {row['model']} seed={seed} "
                        f"BA={row['validation']['balanced_accuracy']:.4f}",
                        flush=True,
                    )
        expected_keys = {
            (variant, f"Q{q}_PCA{q}", seed)
            for q in MODEL_SIZES
            for seed in SEEDS
            for variant in VARIANTS
        }
        actual_keys = {
            (row["variant"], row["model"], row["seed"])
            for row in results["variants"]
            if row.get("status") == "completed"
        }
        if actual_keys != expected_keys:
            raise RuntimeError("B/C result set is incomplete or contains unexpected runs")
        observed_exclusive = {
            "circuit_executions": sum(
                row["local_circuit_executions"] for row in results["variants"]
            ),
            "shots": sum(row["local_shots"] for row in results["variants"]),
            "logical_pubs": sum(row["logical_pubs"] for row in results["variants"]),
        }
        observed_total = {
            key: observed_exclusive[key] + estimate["shared_setup"][key]
            for key in observed_exclusive
        }
        if observed_total != estimate["total"]:
            raise RuntimeError(
                f"Observed resource accounting mismatch: {observed_total}"
            )
        results["status"] = "completed"
        results["elapsed_seconds"] = time.monotonic() - started
        results["exclusive_resource_totals"] = observed_exclusive
        results["shared_setup_resource_totals"] = estimate["shared_setup"]
        results["local_circuit_executions_total"] = observed_total[
            "circuit_executions"
        ]
        results["local_shots_total"] = observed_total["shots"]
        results["logical_pubs_total"] = observed_total["logical_pubs"]
        _atomic_json(result_path, results)
        manifest["status"] = "completed"
        manifest["elapsed_seconds"] = results["elapsed_seconds"]
        _atomic_json(manifest_path, manifest)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["last_completed_variant_count"] = len(results["variants"])
        _atomic_json(manifest_path, manifest)
        results["status"] = "failed"
        results["error"] = manifest["error"]
        _atomic_json(result_path, results)
        raise
    return run_dir


def run_smoke(output_dir: Path | None = None) -> dict[str, Any]:
    from tempfile import TemporaryDirectory

    owns_temp = output_dir is None
    temporary = TemporaryDirectory(prefix="qnim_spsa_bc_smoke_") if owns_temp else None
    root = Path(temporary.name) if temporary is not None else output_dir
    assert root is not None
    q, seed, shots, steps, batch_size = 8, 42, 8, 1, 16
    backend, circuit_info = v2.build_measurement_circuits(q)
    rng = np.random.default_rng(9001)
    train_labels = np.repeat(np.arange(N_CLASSES), 4).astype(np.int64)
    split = {
        "train_angles": rng.uniform(-1.0, 1.0, size=(len(train_labels), q)),
        "train_labels": train_labels,
        "train_indices": np.arange(len(train_labels), dtype=np.int64),
        "validation_angles": rng.uniform(-1.0, 1.0, size=(N_CLASSES, q)),
        "validation_labels": np.arange(N_CLASSES, dtype=np.int64),
        "validation_indices": np.arange(100, 100 + N_CLASSES, dtype=np.int64),
        "head_indices": np.asarray(
            [4 * class_id for class_id in range(N_CLASSES)], dtype=np.int64
        ),
    }
    shared = _make_shared_state(
        backend=backend,
        circuit_info=circuit_info,
        split=split,
        seed=seed,
        shots=shots,
        steps=steps,
        batch_size=batch_size,
        head_examples_per_class=1,
        diagnostic_examples_per_class=1,
    )
    # The smoke protocol uses initial and final checkpoints only.
    shared["common_configuration"]["diagnostic_steps"] = [0, 1]
    shared["step_plan"] = shared["step_plan"][:steps]
    shared["step_plan_sha256"] = _canonical_sha256(shared["step_plan"])
    shared["diagnostic_simulator_seeds"] = {
        "0": shared["diagnostic_step_0"]["simulator_seed"],
        "1": _derive_simulator_seed(seed, q, 1, 3),
    }
    shared["shared_state_sha256"] = _canonical_sha256(
        {key: value for key, value in shared.items() if key != "shared_state_sha256"}
    )
    split_for_run = {
        **split,
        "train_angles": split["train_angles"],
        "train_labels": split["train_labels"],
    }
    output = {"variants": {}, "test_accessed": False, "ibm_jobs_submitted": False}
    for variant in VARIANTS:
        checkpoint_path = root / variant / "checkpoint.json"
        fingerprint = _canonical_sha256(
            {
                "smoke": True,
                "variant": variant,
                "shared_state_sha256": shared["shared_state_sha256"],
                "repeats": MEASUREMENT_REPEATS[variant],
            }
        )
        row = _run_variant(
            variant=variant,
            backend=backend,
            circuit_info=circuit_info,
            split=split_for_run,
            shared=shared,
            checkpoint_path=checkpoint_path,
            fingerprint=fingerprint,
            shots=shots,
            steps=steps,
        )
        checkpoint = _read_json(checkpoint_path)
        if len(checkpoint["history"]) != steps:
            raise AssertionError("Smoke did not persist every SPSA step")
        record = checkpoint["history"][0]
        expected_repeats = MEASUREMENT_REPEATS[variant]
        if (
            len(record["positive_losses"]) != expected_repeats
            or len(record["negative_losses"]) != expected_repeats
            or record["delta"] != shared["step_plan"][0]["delta"]
        ):
            raise AssertionError("Smoke SPSA repetition or perturbation log mismatch")
        output["variants"][variant] = row
    b_checkpoint = _read_json(root / "B" / "checkpoint.json")
    c_checkpoint = _read_json(root / "C" / "checkpoint.json")
    b = b_checkpoint["history"][0]
    c = c_checkpoint["history"][0]
    if (
        b["batch_global_indices"] != c["batch_global_indices"]
        or b["delta"] != c["delta"]
        or b["positive_simulator_seeds"][0] != c["positive_simulator_seeds"][0]
        or b["negative_simulator_seeds"][0] != c["negative_simulator_seeds"][0]
        or output["variants"]["B"]["head_parameters_sha256"]
        != output["variants"]["C"]["head_parameters_sha256"]
        or output["variants"]["B"]["split_indices_sha256"]
        != output["variants"]["C"]["split_indices_sha256"]
    ):
        raise AssertionError("B and C did not share batch, perturbation, and first seeds")
    if set(c["positive_simulator_seeds"]).intersection(c["negative_simulator_seeds"]):
        raise AssertionError("C positive and negative simulator seeds are not independent")
    if (
        len(c["positive_losses"]) != 3
        or len(c["negative_losses"]) != 3
        or not np.isclose(c["positive_loss_mean"], np.mean(c["positive_losses"]))
        or not np.isclose(c["negative_loss_mean"], np.mean(c["negative_losses"]))
        or b_checkpoint["diagnostics"][0] != c_checkpoint["diagnostics"][0]
        or b_checkpoint["diagnostics"][0]["unperturbed"] is not True
        or b_checkpoint["diagnostics"][0]["global_indices"]
        != c_checkpoint["diagnostics"][0]["global_indices"]
    ):
        raise AssertionError("Smoke failed loss aggregation or fixed-diagnostic checks")
    diagnostic_set = set(shared["diagnostic_indices"])
    if any(
        diagnostic_set.intersection(record["batch_global_indices"])
        for record in b_checkpoint["history"] + c_checkpoint["history"]
    ):
        raise AssertionError("Smoke used a diagnostic row for SPSA")
    output["resource_estimate_smoke"] = {
        "shared_setup_circuits": 39 + 39,
        "B_exclusive_circuits": 96 + 39 + 39,
        "C_exclusive_circuits": 288 + 39 + 39,
        "total_circuits": 39 + 39 + 96 + 39 + 39 + 288 + 39 + 39,
        "shared_setup_shots": (39 + 39) * shots,
        "B_exclusive_shots": (96 + 39 + 39) * shots,
        "C_exclusive_shots": (288 + 39 + 39) * shots,
        "total_shots": (39 + 39 + 96 + 39 + 39 + 288 + 39 + 39) * shots,
    }
    if temporary is not None:
        temporary.cleanup()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Run the full Q16/Q20/Q24 study")
    mode.add_argument("--smoke", action="store_true", help="Run a tiny synthetic Q8 B/C smoke test")
    mode.add_argument("--resume", metavar="RUN_ID", help="Resume a compatible incomplete full run")
    args = parser.parse_args()
    if args.smoke:
        result = run_smoke()
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if not args.execute and args.resume is None:
        print(json.dumps(estimate_resources(), indent=2, allow_nan=False))
        return
    run_dir = run_full(resume_id=args.resume)
    print(run_dir)


if __name__ == "__main__":
    main()
