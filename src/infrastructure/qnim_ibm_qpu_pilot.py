"""Safe support utilities for the isolated IBM QPU pilot.

This module deliberately does not import Qiskit or create circuits. Account
queries and sampler submissions are separate, explicit operations.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np


PILOT_EXPERIMENT_ID = "QNIM_IBM_QPU_PILOT_V1"
SCALING_EXPERIMENT_ID = "QNIM_IBM_QPU_SCALING_V1"
PILOT_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "scaling_study"
    / "qnim_ibm_qpu_pilot_v1"
    / "protocol.json"
)
PILOT_JOB_RECORD_DIR = PILOT_PROTOCOL_PATH.parent / "jobs"
SCALING_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "scaling_study"
    / "qnim_ibm_qpu_scaling_v1"
    / "protocol.json"
)
SCALING_JOB_RECORD_DIR = SCALING_PROTOCOL_PATH.parent / "jobs"
SCALING_AUTHORIZATION_PATH = (
    SCALING_PROTOCOL_PATH.parent / "submission_authorization.json"
)
SCALING_AUTHORIZATION_DIR = SCALING_PROTOCOL_PATH.parent / "submission_authorizations"
SCALING_RESUME_AUTHORIZATION_PATH = (
    SCALING_PROTOCOL_PATH.parent / "submission_authorization_resume.json"
)
SCALING_MAX_JOBS = 9
SCALING_MAX_PUBS = 420
SCALING_MAX_SHOTS = 53_760
PILOT_TRANSPILER_CONFIGURATION = {
    "optimization_level": 1,
    "seed_transpiler": 42,
}
CANARY_MAX_JOBS = 1
CANARY_MAX_PUBS = 1
CANARY_MAX_SHOTS = 64
CANARY_EXCEPTION_SCOPE = {
    "experiment_id": PILOT_EXPERIMENT_ID,
    "phase": "canary",
    "backend": "ibm_marrakesh",
    "logical_qubits": 8,
    "physical_layout": [3, 4, 5, 6, 7, 8, 9, 10],
    "jobs": 1,
    "pubs": 1,
    "shots": 64,
    "submission_enabled": False,
    "history_status": "usage_unknown",
}
LEDGER_MANIFEST_NAME = "ledger_manifest.json"
LEDGER_EVENTS_NAME = "events.jsonl"
JOB_STATES = frozenset(
    {
        "submission_intent",
        "submission_unknown",
        "submitted",
        "completion_unknown",
        "completed_unhashed",
        "evaluation_incomplete",
        "completed",
        "failed",
        "cancelled",
    }
)
JOB_BLOCKING_STATES = frozenset(
    {
        "submission_intent",
        "submission_unknown",
        "submitted",
        "completion_unknown",
        "completed_unhashed",
        "evaluation_incomplete",
        "failed",
        "cancelled",
    }
)
JOB_RECONCILABLE_STATES = JOB_BLOCKING_STATES - {"failed", "cancelled"}
JOB_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})
JOB_UPDATE_TRANSITIONS = {
    "submission_intent": frozenset({"submission_unknown", "submitted"}),
    "submission_unknown": frozenset(),
    "submitted": frozenset(
        {"completion_unknown", "completed_unhashed", "evaluation_incomplete"}
    ),
    "completion_unknown": frozenset(),
    "completed_unhashed": frozenset(),
    "evaluation_incomplete": frozenset(),
    "completed": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}
JOB_IMMUTABLE_FIELDS = frozenset(
    {
        "record_id",
        "experiment_id",
        "run_id",
        "phase",
        "protocol_hash",
        "dataset_hashes",
        "dataset_provenance",
        "pca_hash",
        "source_circuit_sha256",
        "parameter_hash",
        "logical_qubits",
        "backend",
        "physical_layout",
        "transpiler_configuration",
        "optimizer_state",
        "random_seed",
        "sampling_policy",
        "calibration_metadata",
        "pubs",
        "circuits",
        "shots_per_pub",
        "shots",
        "circuit_sha256",
        "result_sha256",
        "result_file",
        "human_acceptance",
        "reconciliation",
        "exceptional_canary_authorization_id",
        "submission_authorization_id",
        "submission_authorization_sha256",
        "submission_authorization_run_id",
        "submission_authorization_file",
        "job_tags",
    }
)
JOB_MUTABLE_FIELDS = frozenset(
    {
        "status",
        "job_id",
        "job_id_persisted_time",
        "failure_type",
        "runtime_reported_status",
        "completion_time",
        "cancel_requested",
        "result_sha256",
        "result_file",
        "qpu_seconds",
        "resource_units",
        "metrics_unavailable_type",
        "evaluation_loss",
        "validation_metrics",
        "validation_y_true",
        "validation_y_pred",
        "validation_probabilities",
        "validation_indices",
        "validation_y_pred_zne",
        "validation_probabilities_zne",
        "canary_validation",
        "submitted_circuit_sha256",
        "runtime_tags",
        "runtime_status",
        "weights_updated",
        "spsa_model_updates",
        "steps_completed",
    }
)


class PilotPreflightError(RuntimeError):
    """Raised when a pilot precondition cannot be established."""


class PilotBudgetError(ValueError):
    """Raised when the declared QPU budget would be exceeded."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parameter_sha256(parameters: np.ndarray) -> str:
    values = np.ascontiguousarray(parameters, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def load_protocol(path: Path = PILOT_PROTOCOL_PATH) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("experiment_id") != PILOT_EXPERIMENT_ID:
        raise PilotPreflightError("Unexpected pilot experiment identity")
    if not isinstance(protocol.get("submission_enabled"), bool):
        raise PilotPreflightError("Protocol submission_enabled must be a boolean")
    return protocol


def _installed_version(distribution: str) -> Optional[str]:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def local_preflight(protocol: Mapping[str, Any]) -> dict[str, Any]:
    pins = protocol["software"]
    installed = {
        "qiskit": _installed_version("qiskit"),
        "qiskit-ibm-runtime": _installed_version("qiskit-ibm-runtime"),
        "qiskit-aer": _installed_version("qiskit-aer"),
        "qiskit-machine-learning": _installed_version("qiskit-machine-learning"),
    }
    pin_matches = {
        name: installed[name] == pins[name]
        for name in ("qiskit", "qiskit-ibm-runtime")
    }
    if installed["qiskit-ibm-runtime"] is None:
        compatibility = "unverified_runtime_not_installed"
    elif installed["qiskit-ibm-runtime"] != pins["qiskit-ibm-runtime"]:
        compatibility = "runtime_version_mismatch"
    elif installed["qiskit"] != pins["qiskit"]:
        compatibility = "qiskit_version_mismatch"
    else:
        compatibility = "declared_versions_match_api_compatibility_unverified"
    return {
        "experiment_id": protocol["experiment_id"],
        "installed_versions": installed,
        "declared_pins": {
            "qiskit": pins["qiskit"],
            "qiskit-ibm-runtime": pins["qiskit-ibm-runtime"],
        },
        "declared_versions_match": pin_matches,
        "runtime_api_compatibility": compatibility,
        "account_query_performed": False,
        "sampler_job_submitted": False,
    }


def safe_instance_metadata(service: Any) -> dict[str, Optional[str]]:
    result: dict[str, Optional[str]] = {"instance": None, "region": None}
    for source in (service, getattr(service, "_account", None)):
        if source is None:
            continue
        for key in result:
            value = (
                source.get(key)
                if isinstance(source, Mapping)
                else getattr(source, key, None)
            )
            if isinstance(value, str) and value:
                result[key] = value
    return result


def _backend_edges(backend: Any) -> set[tuple[int, int]]:
    coupling = getattr(backend, "coupling_map", None)
    if coupling is None:
        target = getattr(backend, "target", None)
        builder = getattr(target, "build_coupling_map", None)
        if callable(builder):
            coupling = builder()
    get_edges = getattr(coupling, "get_edges", None)
    if not callable(get_edges):
        return set()
    return {
        (int(left), int(right))
        for left, right in get_edges()
        if int(left) != int(right)
    }


def validate_connected_layout(
    layout: Sequence[int],
    edges: Sequence[Sequence[int]] | set[tuple[int, int]],
    *,
    logical_qubits: int = 8,
    backend_qubits: Optional[int] = None,
) -> tuple[int, ...]:
    values = tuple(layout)
    if len(values) != logical_qubits:
        raise ValueError(f"Layout must contain exactly {logical_qubits} physical qubits")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError("Layout entries must be integer physical-qubit indices")
    if len(set(values)) != len(values):
        raise ValueError("Layout physical-qubit indices must be unique")
    if any(value < 0 for value in values):
        raise ValueError("Layout indices cannot be negative")
    if backend_qubits is not None and any(value >= backend_qubits for value in values):
        raise ValueError("Layout contains a qubit outside the selected backend")
    undirected = {
        (min(int(left), int(right)), max(int(left), int(right)))
        for left, right in edges
    }
    for left, right in zip(values, values[1:]):
        if (min(left, right), max(left, right)) not in undirected:
            raise ValueError("Layout is not a connected path in the backend coupling map")
    return values


def find_connected_linear_layouts(
    edges: Sequence[Sequence[int]] | set[tuple[int, int]],
    backend_qubits: int,
    *,
    logical_qubits: int = 8,
    limit: int = 20,
    max_expansions: int = 100_000,
) -> dict[str, Any]:
    adjacency = {qubit: set() for qubit in range(backend_qubits)}
    for left, right in edges:
        left, right = int(left), int(right)
        if left == right or left not in adjacency or right not in adjacency:
            continue
        adjacency[left].add(right)
        adjacency[right].add(left)

    layouts: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    expansions = 0
    truncated = False

    def visit(path: tuple[int, ...]) -> None:
        nonlocal expansions, truncated
        if len(layouts) >= limit or expansions >= max_expansions:
            truncated = True
            return
        if len(path) == logical_qubits:
            reverse = tuple(reversed(path))
            canonical = min(path, reverse)
            if canonical not in seen:
                seen.add(canonical)
                layouts.append(list(path))
            return
        for neighbor in sorted(adjacency[path[-1]] - set(path)):
            expansions += 1
            if expansions > max_expansions:
                truncated = True
                return
            visit(path + (neighbor,))
            if len(layouts) >= limit or truncated:
                return

    for start in range(backend_qubits):
        visit((start,))
        if len(layouts) >= limit or truncated:
            break
    return {
        "layouts": layouts,
        "truncated": truncated,
        "search_expansions": expansions,
        "logical_qubits": logical_qubits,
    }


def query_ibm_preflight(token: str) -> dict[str, Any]:
    """Query account-visible backend metadata; call only on explicit request."""
    if not token:
        return {
            "authenticated": False,
            "diagnostic": "No IBM token was supplied; no login was attempted.",
            "backends": [],
            "sampler_job_submitted": False,
        }
    try:
        import qiskit_ibm_runtime
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService(
            channel="ibm_quantum_platform",
            token=token,
        )
        backends = service.backends()
    except Exception as exc:
        return {
            "authenticated": False,
            "diagnostic": f"IBM preflight failed ({type(exc).__name__}); no job was submitted.",
            "backends": [],
            "sampler_job_submitted": False,
        }

    reports = []
    for backend in backends:
        try:
            status_obj = backend.status()
            status = {
                "operational": getattr(status_obj, "operational", None),
                "pending_jobs": getattr(status_obj, "pending_jobs", None),
                "message": getattr(status_obj, "status_msg", None),
            }
        except Exception as exc:
            status = {"error": type(exc).__name__}
        try:
            edges = _backend_edges(backend)
            backend_qubits = int(backend.num_qubits)
            layouts = find_connected_linear_layouts(edges, backend_qubits)
            target = getattr(backend, "target", None)
            operations = sorted(
                str(name) for name in getattr(target, "operation_names", ())
            )
            reports.append(
                {
                    "name": str(backend.name),
                    "qubit_count": backend_qubits,
                    "status": status,
                    "target_instructions": operations,
                    "coupling_edges": [list(edge) for edge in sorted(edges)],
                    "connected_eight_qubit_linear_layouts": layouts,
                }
            )
        except Exception as exc:
            reports.append(
                {
                    "name": str(getattr(backend, "name", "unknown")),
                    "diagnostic": f"Metadata unavailable ({type(exc).__name__})",
                }
            )

    try:
        session_available = hasattr(qiskit_ibm_runtime, "Session")
        batch_available = hasattr(qiskit_ibm_runtime, "Batch")
    except NameError:
        session_available = False
        batch_available = False
    return {
        "authenticated": True,
        **safe_instance_metadata(service),
        "backends": reports,
        "runtime_client_session_symbol": session_available,
        "runtime_client_batch_symbol": batch_available,
        "plan_session_capability": "not established by client metadata",
        "resource_quota": "not exposed by this preflight",
        "sampler_job_submitted": False,
    }


def verify_dataset_provenance(
    dataset_dir: Path,
    protocol: Mapping[str, Any],
    repository_root: Path,
) -> dict[str, Any]:
    dataset_cfg = protocol["dataset"]
    expected_manifest_hash = dataset_cfg["dataset_manifest_sha256"].lower()
    manifest_path = dataset_dir / "dataset_manifest.json"
    metadata_path = dataset_dir / "dataset_metadata.json"
    if not manifest_path.is_file() or not metadata_path.is_file():
        raise PilotPreflightError("Dataset manifest or metadata is missing")
    actual_manifest_hash = sha256_file(manifest_path)
    if actual_manifest_hash != expected_manifest_hash:
        raise PilotPreflightError("Dataset manifest hash does not match the pilot protocol")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != dataset_cfg["dataset_id"]:
        raise PilotPreflightError("Unexpected dataset identity")
    if metadata.get("dataset_id") != dataset_cfg["dataset_id"]:
        raise PilotPreflightError("Dataset metadata identity mismatch")
    if manifest.get("protocol", {}).get("test_created_or_loaded") is not False:
        raise PilotPreflightError("Pilot input must have no test split or test arrays")
    if metadata.get("final_test", {}).get("generated") is not False:
        raise PilotPreflightError("Dataset metadata does not seal the test split")
    if metadata.get("final_test", {}).get("loaded") is not False:
        raise PilotPreflightError("Dataset metadata reports test data was loaded")

    generation = metadata.get("generation", {})
    if generation.get("strict_physics") is not True:
        raise PilotPreflightError("Dataset was not generated with strict_physics=True")
    if generation.get("fallback_allowed") is not False:
        raise PilotPreflightError("Dataset provenance permits a waveform fallback")
    if generation.get("waveform_source") != "PyCBC":
        raise PilotPreflightError("Dataset waveform source is not PyCBC")
    if not generation.get("approximant"):
        raise PilotPreflightError("Dataset approximant is not recorded")
    if not generation.get("class_injectors"):
        raise PilotPreflightError("Dataset injection configuration is missing")
    if generation.get("class_count") != protocol["model"]["classes"]:
        raise PilotPreflightError("Dataset class count differs from the pilot protocol")
    if generation.get("detector_noise_included") is not False:
        raise PilotPreflightError("Unexpected detector-noise provenance")

    pca = metadata.get("pca", {})
    if pca.get("fit_split") != "train_only":
        raise PilotPreflightError("PCA must be fitted on training data only")
    if pca.get("scaler_fit_split") != "train_only":
        raise PilotPreflightError("Scaler must be fitted on training data only")

    manifest_files = manifest.get("file_sha256", {})
    expected_files = dataset_cfg["file_sha256"]
    for filename, expected_hash in expected_files.items():
        if filename not in manifest_files:
            raise PilotPreflightError(f"Dataset manifest does not list {filename}")
        if manifest_files[filename].lower() != expected_hash.lower():
            raise PilotPreflightError(f"Protocol and dataset manifest disagree for {filename}")
        path = dataset_dir / filename
        if not path.is_file() or sha256_file(path) != expected_hash.lower():
            raise PilotPreflightError(f"Dataset file hash mismatch: {filename}")
    if any("test" in name.lower() for name in manifest_files):
        raise PilotPreflightError("Dataset manifest lists a test artifact")

    source_hashes = metadata.get("generator_source_hashes", {})
    if not source_hashes:
        raise PilotPreflightError("Generator source hashes are absent")
    for relative_path, expected_hash in source_hashes.items():
        source_path = repository_root / relative_path
        if not source_path.is_file() or sha256_file(source_path) != expected_hash.lower():
            raise PilotPreflightError(f"Generator source hash mismatch: {relative_path}")

    runtime = metadata.get("runtime_versions", {})
    if not runtime.get("pycbc") or not runtime.get("numpy"):
        raise PilotPreflightError("Waveform-generation runtime versions are incomplete")
    return {
        "dataset_id": dataset_cfg["dataset_id"],
        "dataset_manifest_sha256": actual_manifest_hash,
        "file_sha256": {
            filename: expected_hash.lower()
            for filename, expected_hash in expected_files.items()
        },
        "pca_sha256": expected_files["pca_state.npz"],
        "strict_physics": True,
        "fallback_allowed": False,
        "waveform_source": generation["waveform_source"],
        "approximant": generation["approximant"],
        "class_names": generation["class_names"],
        "dataset_seed": generation["dataset_seed"],
        "injection_parameter_ranges": {
            "mass1_msun_range": generation["mass1_msun_range"],
            "mass2_msun_range": generation["mass2_msun_range"],
            "distance_mpc_range": generation["distance_mpc_range"],
            "duration_seconds": generation["duration_seconds"],
            "sample_rate_hz": generation["sample_rate_hz"],
            "f_lower_hz": generation["f_lower_hz"],
        },
        "label_files": {
            "y_train": expected_files["y_train.npy"],
            "y_validation": expected_files["y_val.npy"],
        },
        "injectors": generation["class_injectors"],
        "whitening": generation["whitening"],
        "generator_source_hashes": source_hashes,
        "generation_runtime_versions": runtime,
        "test_split_created_or_loaded": False,
        "detector_noise_included": False,
        "event_level_parameter_ledger_present": bool(
            generation.get("event_parameter_ledger")
        ),
        "scientific_scope": "strict PyCBC simulated injections; no detector noise or observed events",
        "physical_astrophysical_claim_authorized": False,
    }


@dataclass(frozen=True)
class PilotSplits:
    """Train/validation-only container; intentionally has no test attributes."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray

    @property
    def n_classes(self) -> int:
        return int(np.max(self.y_train)) + 1


def load_train_validation_splits(
    dataset_dir: Path,
    protocol: Mapping[str, Any],
    repository_root: Path,
) -> tuple[PilotSplits, dict[str, Any]]:
    provenance = verify_dataset_provenance(dataset_dir, protocol, repository_root)
    files = protocol["dataset"]["input_files"]
    X_train = np.load(dataset_dir / files["X_train"], allow_pickle=False)
    y_train = np.load(dataset_dir / files["y_train"], allow_pickle=False)
    X_val = np.load(dataset_dir / files["X_val"], allow_pickle=False)
    y_val = np.load(dataset_dir / files["y_val"], allow_pickle=False)

    expected = protocol["dataset"]["shapes"]
    if list(X_train.shape) != expected["X_train"] or list(X_val.shape) != expected["X_val"]:
        raise PilotPreflightError("Train/validation feature shapes differ from protocol")
    if list(y_train.shape) != expected["y_train"] or list(y_val.shape) != expected["y_val"]:
        raise PilotPreflightError("Train/validation label shapes differ from protocol")
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise PilotPreflightError("Train/validation features contain non-finite values")
    classes = protocol["model"]["classes"]
    if not np.array_equal(np.unique(y_train), np.arange(classes)):
        raise PilotPreflightError("Training labels do not match the declared classes")
    if not np.array_equal(np.unique(y_val), np.arange(classes)):
        raise PilotPreflightError("Validation labels do not match the declared classes")
    n_features = protocol["model"]["input_dimension"]
    return (
        PilotSplits(
            X_train=np.asarray(X_train[:, :n_features], dtype=np.float64),
            y_train=np.asarray(y_train, dtype=np.int64),
            X_val=np.asarray(X_val[:, :n_features], dtype=np.float64),
            y_val=np.asarray(y_val, dtype=np.int64),
        ),
        provenance,
    )


def estimate_resources(protocol: Mapping[str, Any]) -> dict[str, int]:
    local = protocol["local_pretraining"]
    hardware = protocol["hardware_spsa"]
    validation = protocol["validation"]
    budget = protocol["resource_budget"]
    n_train = int(protocol["dataset"]["shapes"]["y_train"][0])
    n_classes = int(protocol["model"]["classes"])
    iterations = int(local["max_iterations"])
    feynman_parameters = min(int(local["n_feynman_params"]), int(protocol["model"]["logical_qubits"]))
    batch_size = min(int(local["batch_size"]), n_train)
    reference_examples = min(max(128, 10 * n_classes), n_train)
    readout_samples = min(200, n_train)
    refit_every = int(local["readout_refit_every"])
    refits = iterations // refit_every if refit_every else 0

    local_batch_calls = 1 + iterations * (7 + 8 * feynman_parameters)
    local_reference_runs = iterations
    local_readout_runs = 1 + refits
    local_objective_calls = local_batch_calls + local_reference_runs
    local_pubs = (
        local_batch_calls * batch_size
        + local_reference_runs * reference_examples
        + local_readout_runs * readout_samples
    )
    local_runs = local_batch_calls + local_reference_runs + local_readout_runs
    local_shots = (
        local_batch_calls * batch_size * int(local["shots"])
        + local_reference_runs * reference_examples * int(local["reference_shots"])
        + local_readout_runs * readout_samples * int(local["shots"])
    )

    steps = int(hardware["steps"])
    hardware_batch = int(hardware["batch_size"])
    hardware_shots = int(hardware["shots"])
    reference_every = int(hardware["reference_every"])
    reference_runs = steps // reference_every if reference_every else 0
    reference_examples_hw = int(hardware["reference_examples"])
    reference_shots = int(hardware["reference_shots"])
    zne_multiplier = len(validation["zne_scale_factors"]) if validation["use_zne"] else 1
    validation_examples = int(validation["examples"])
    validation_shots = int(validation["shots"])
    validation_runs = 1 if validation_examples else 0

    hardware_jobs = 2 * steps + reference_runs
    hardware_pubs = (
        2 * steps * hardware_batch
        + reference_runs * reference_examples_hw
    )
    hardware_shots_total = (
        2 * steps * hardware_batch * hardware_shots
        + reference_runs * reference_examples_hw * reference_shots
    )
    validation_pubs = validation_runs * validation_examples * zne_multiplier
    validation_shots_total = validation_pubs * validation_shots
    total_qpu_jobs = hardware_jobs + validation_runs
    total_qpu_pubs = hardware_pubs + validation_pubs
    total_qpu_shots = hardware_shots_total + validation_shots_total

    estimate = {
        "local_qnspsa_objective_calls": local_objective_calls,
        "local_sampler_runs": local_runs,
        "local_pubs_and_circuits": local_pubs,
        "local_shots": local_shots,
        "local_reference_evaluations": local_reference_runs,
        "local_readout_warm_start_and_refit_runs": local_readout_runs,
        "hardware_spsa_steps": steps,
        "hardware_plus_minus_evaluations": 2 * steps,
        "hardware_reference_evaluations": reference_runs,
        "hardware_qpu_jobs": hardware_jobs,
        "hardware_pubs_and_circuits": hardware_pubs,
        "hardware_shots": hardware_shots_total,
        "validation_zne_multiplier": zne_multiplier,
        "validation_qpu_jobs": validation_runs,
        "validation_pubs_and_circuits": validation_pubs,
        "validation_shots": validation_shots_total,
        "total_qpu_jobs": total_qpu_jobs,
        "total_qpu_pubs_and_circuits": total_qpu_pubs,
        "total_qpu_shots": total_qpu_shots,
        "qpu_seconds": -1,
        "resource_units": -1,
    }
    enforce_resource_budget(protocol, estimate)
    return estimate


def enforce_resource_budget(
    protocol: Mapping[str, Any], estimate: Mapping[str, int]
) -> None:
    budget = protocol["resource_budget"]
    checks = (
        ("total_qpu_jobs", "max_qpu_jobs"),
        ("total_qpu_shots", "max_total_qpu_shots"),
        ("hardware_spsa_steps", "max_optimization_steps"),
        ("validation_examples", "max_validation_examples"),
    )
    for estimate_key, budget_key in checks:
        actual = (
            int(protocol["validation"]["examples"])
            if estimate_key == "validation_examples"
            else int(estimate[estimate_key])
        )
        limit = int(budget[budget_key])
        if actual > limit:
            raise PilotBudgetError(
                f"{estimate_key}={actual} exceeds {budget_key}={limit}"
            )


def require_submission_enabled(
    protocol: Mapping[str, Any], submit_requested: bool
) -> None:
    if not submit_requested:
        raise PilotPreflightError("Submission was not explicitly requested")
    if protocol.get("submission_enabled") is not True:
        raise PilotPreflightError(
            "QPU submission is disabled in this development-stage protocol"
        )


def validate_pilot_job_context(
    store: Any,
    metadata: Mapping[str, Any],
    *,
    optimization_steps: Optional[int] = None,
    validation_examples: Optional[int] = None,
) -> None:
    if metadata.get("experiment_id") != PILOT_EXPERIMENT_ID:
        return
    protocol = load_protocol()
    require_submission_enabled(protocol, submit_requested=True)
    required_directory = PILOT_JOB_RECORD_DIR.resolve()
    if store.directory.resolve() != required_directory:
        raise PilotPreflightError(
            "Pilot jobs must use the shared protocol job ledger"
        )
    budget = protocol["resource_budget"]
    if (
        store.max_jobs is None
        or store.max_jobs > int(budget["max_qpu_jobs"])
        or store.max_shots is None
        or store.max_shots > int(budget["max_total_qpu_shots"])
    ):
        raise PilotPreflightError("Pilot job ledger is missing or weakens hard budgets")
    if metadata.get("protocol_hash") != sha256_file(PILOT_PROTOCOL_PATH):
        raise PilotPreflightError("Pilot job protocol hash does not match the current protocol")
    phase = metadata.get("phase")
    if phase not in {"canary", "pilot"}:
        raise PilotPreflightError("Pilot jobs require an explicit canary or pilot phase")
    if (
        metadata.get("backend") != "ibm_marrakesh"
        or list(metadata.get("physical_layout", ())) != [3, 4, 5, 6, 7, 8, 9, 10]
    ):
        raise PilotPreflightError(
            "Pilot identity is frozen to Marrakesh layout [3,4,5,6,7,8,9,10]"
        )
    transpiler_configuration = metadata.get("transpiler_configuration", {})
    if (
        transpiler_configuration.get("optimization_level")
        != PILOT_TRANSPILER_CONFIGURATION["optimization_level"]
        or transpiler_configuration.get("seed_transpiler")
        != PILOT_TRANSPILER_CONFIGURATION["seed_transpiler"]
        or transpiler_configuration.get("initial_layout")
        != list(metadata.get("physical_layout", ()))
    ):
        raise PilotPreflightError(
            "Pilot transpilation metadata must pin optimization level 1, seed 42, and the selected layout"
        )
    store.require_usage_verified()
    authorization = metadata.get("authorization", {})
    if phase == "canary":
        if (
            authorization.get("phase") != "canary"
            or not str(authorization.get("authorized_by", "")).strip()
            or metadata.get("run_id") is None
        ):
            raise PilotPreflightError(
                "Canary requires its separate explicit authorization"
            )
    else:
        if (
            authorization.get("phase") != "pilot"
            or not str(authorization.get("authorized_by", "")).strip()
        ):
            raise PilotPreflightError(
                "Pilot requires its separate explicit authorization"
            )
        accepted_canary = store.require_accepted_canary(
            str(metadata.get("canary_job_id", ""))
        )
        if (
            metadata.get("backend") != accepted_canary.get("backend")
            or list(metadata.get("physical_layout", ()))
            != accepted_canary.get("physical_layout")
            or metadata.get("transpiler_configuration")
            != accepted_canary.get("transpiler_configuration")
        ):
            raise PilotPreflightError(
                "Pilot backend, layout, and transpilation must match the accepted canary"
            )
    if optimization_steps is not None and optimization_steps > int(
        budget["max_optimization_steps"]
    ):
        raise PilotBudgetError("Hardware SPSA steps exceed the pilot limit")
    if validation_examples is not None and validation_examples > int(
        budget["max_validation_examples"]
    ):
        raise PilotBudgetError("Hardware validation examples exceed the pilot limit")


def save_parameter_checkpoint(
    directory: Path,
    checkpoint_name: str,
    parameters: np.ndarray,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    if not checkpoint_name or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for char in checkpoint_name
    ):
        raise ValueError("checkpoint_name contains unsafe filename characters")
    values = np.asarray(parameters, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Checkpoint parameters must be a finite vector")
    directory.mkdir(parents=True, exist_ok=True)
    array_path = directory / f"{checkpoint_name}.npz"
    metadata_path = directory / f"{checkpoint_name}.json"
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=directory,
            prefix=f".{checkpoint_name}.",
            suffix=".npz.tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            np.savez_compressed(stream, parameters=values)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, array_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    payload = {
        **dict(metadata),
        "checkpoint_name": checkpoint_name,
        "parameter_sha256": parameter_sha256(values),
        "array_file_sha256": sha256_file(array_path),
        "created_at": utc_now(),
    }
    payload["checkpoint_metadata_sha256"] = canonical_json_sha256(payload)
    _atomic_json(metadata_path, payload)
    return payload


def verify_parameter_checkpoint(directory: Path, checkpoint_name: str) -> dict[str, Any]:
    array_path = directory / f"{checkpoint_name}.npz"
    metadata_path = directory / f"{checkpoint_name}.json"
    if not array_path.is_file() or not metadata_path.is_file():
        raise PilotPreflightError("Checkpoint array or metadata is missing")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    recorded_metadata_hash = payload.pop("checkpoint_metadata_sha256", None)
    if canonical_json_sha256(payload) != recorded_metadata_hash:
        raise PilotPreflightError("Checkpoint metadata integrity check failed")
    if sha256_file(array_path) != payload.get("array_file_sha256"):
        raise PilotPreflightError("Checkpoint array hash does not match metadata")
    with np.load(array_path, allow_pickle=False) as archive:
        parameters = archive["parameters"]
    if parameter_sha256(parameters) != payload.get("parameter_sha256"):
        raise PilotPreflightError("Checkpoint parameter hash does not match metadata")
    payload["checkpoint_metadata_sha256"] = recorded_metadata_hash
    return payload


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False, default=_json_default)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def write_json_metadata(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_json(path, payload)


@contextmanager
def _exclusive_budget_lock(directory: Path):
    lock_path = directory / ".budget.lock"
    try:
        descriptor = os.open(
            str(lock_path),
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )
    except FileExistsError as exc:
        raise PilotPreflightError(
            "Pilot job ledger is locked or has a stale lock; reconcile before submitting"
        ) from exc
    try:
        os.write(descriptor, f"pid={os.getpid()} time={utc_now()}".encode("ascii"))
        os.fsync(descriptor)
        yield
    finally:
        os.close(descriptor)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


class DurableJobRecordStore:
    """Persist submission intent before network submission and block retries."""

    _UNRESOLVED = JOB_BLOCKING_STATES

    def __init__(
        self,
        directory: Path,
        *,
        max_jobs: Optional[int] = None,
        max_pubs: Optional[int] = None,
        max_shots: Optional[int] = None,
        initial_history_status: str = "usage_unknown",
        history_provenance: Optional[Mapping[str, Any]] = None,
    ):
        self.directory = directory
        self.max_jobs = max_jobs
        self.max_pubs = max_pubs
        self.max_shots = max_shots
        self.directory.mkdir(parents=True, exist_ok=True)
        if initial_history_status not in {"usage_unknown", "verified"}:
            raise ValueError("initial_history_status must be usage_unknown or verified")
        if (
            self.directory.resolve() == PILOT_JOB_RECORD_DIR.resolve()
            and initial_history_status != "usage_unknown"
        ):
            raise PilotPreflightError(
                "The shared pilot ledger cannot be initialized with assumed history"
            )
        self.manifest_path = self.directory / LEDGER_MANIFEST_NAME
        self.events_path = self.directory / LEDGER_EVENTS_NAME
        with _exclusive_budget_lock(self.directory):
            self._initialize_ledger(initial_history_status, history_provenance or {})
        self._verify_ledger()

    def _record_paths(self) -> list[Path]:
        return sorted(
            path
            for path in self.directory.glob("*.json")
            if path.name != LEDGER_MANIFEST_NAME
        )

    def _initialize_ledger(
        self, history_status: str, history_provenance: Mapping[str, Any]
    ) -> None:
        manifest_exists = self.manifest_path.exists()
        events_exist = self.events_path.exists()
        if manifest_exists != events_exist:
            raise PilotPreflightError(
                "Pilot ledger manifest/events are incomplete; manual reconciliation required"
            )
        if manifest_exists:
            return

        unrecognized = [
            item.name
            for item in self.directory.iterdir()
            if item.name != ".budget.lock"
            and not (item.is_file() and item.suffix == ".json")
        ]
        if unrecognized:
            raise PilotPreflightError(
                "Unrecognized files or directories exist in the pilot ledger; "
                "history remains unknown"
            )
        legacy_records = []
        for path in self._record_paths():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PilotPreflightError(
                    "Unrecognized data exists in the pilot ledger directory"
                ) from exc
            if not all(
                key in record
                for key in ("record_id", "experiment_id", "status", "shots", "pubs")
            ):
                raise PilotPreflightError(
                    "Unrecognized JSON exists in the pilot ledger directory"
                )
            legacy_records.append((path.name, record))
        if legacy_records:
            history_status = "usage_unknown"
            provenance = {
                "scope": "legacy records in this repository directory only",
                "account_history_consulted": False,
                "legacy_record_files": [name for name, _ in legacy_records],
                "provided_provenance": dict(history_provenance),
            }
        else:
            provenance = dict(history_provenance) or {
                "scope": "QNIM_IBM_QPU_PILOT_V1 identity in this repository",
                "account_history_consulted": False,
                "basis": "repository inventory only; prior identity usage is unverified",
            }

        protocol = load_protocol()
        manifest = {
            "schema_version": 1,
            "experiment_id": PILOT_EXPERIMENT_ID,
            "ledger_scope": "canary_and_pilot",
            "history_status": history_status,
            "history_provenance": provenance,
            "budget_caps": {
                "max_qpu_jobs": int(protocol["resource_budget"]["max_qpu_jobs"]),
                "max_total_qpu_shots": int(
                    protocol["resource_budget"]["max_total_qpu_shots"]
                ),
                "canary_max_jobs": CANARY_MAX_JOBS,
                "canary_max_pubs": CANARY_MAX_PUBS,
                "canary_max_shots": CANARY_MAX_SHOTS,
            },
            "created_at": utc_now(),
            "event_count": 0,
            "events_head_sha256": None,
        }
        _atomic_json(self.manifest_path, manifest)
        self.events_path.touch(exist_ok=False)
        self._append_event_locked(
            "ledger_initialized",
            {
                "experiment_id": PILOT_EXPERIMENT_ID,
                "history_status": history_status,
                "history_provenance": provenance,
            },
        )
        for name, record in legacy_records:
            self._append_event_locked(
                "legacy_record_imported",
                {"legacy_file": name, "record": record},
            )

    def _read_events_locked(self) -> list[dict[str, Any]]:
        try:
            lines = self.events_path.read_text(encoding="utf-8").splitlines()
            events = [json.loads(line) for line in lines if line]
        except (OSError, json.JSONDecodeError) as exc:
            raise PilotPreflightError(
                "Pilot append-only ledger is unreadable; submissions are blocked"
            ) from exc
        previous_hash = None
        for index, event in enumerate(events, start=1):
            if not isinstance(event, dict):
                raise PilotPreflightError(
                    "Pilot append-only ledger contains a malformed event"
                )
            event_hash = event.get("event_sha256")
            unsigned = {key: value for key, value in event.items() if key != "event_sha256"}
            try:
                hash_matches = canonical_json_sha256(unsigned) == event_hash
            except (TypeError, ValueError):
                hash_matches = False
            if (
                event.get("sequence") != index
                or event.get("previous_event_sha256") != previous_hash
                or not hash_matches
            ):
                raise PilotPreflightError(
                    "Pilot append-only ledger hash chain is invalid; submissions are blocked"
                )
            if event.get("event_type") == "job_reconciled":
                payload = event.get("payload", {})
                if not isinstance(payload, Mapping):
                    raise PilotPreflightError(
                        "A job reconciliation event has malformed payload"
                    )
                reconciliation = payload.get("reconciliation", {})
                if not isinstance(reconciliation, Mapping):
                    raise PilotPreflightError(
                        "A job reconciliation event has malformed metadata"
                    )
                evidence = reconciliation.get("evidence")
                try:
                    evidence_hash = canonical_json_sha256(evidence)
                except (TypeError, ValueError):
                    evidence_hash = None
                record = payload.get("record", {})
                record_reconciliation = (
                    record.get("reconciliation", {})
                    if isinstance(record, Mapping)
                    else {}
                )
                if (
                    not isinstance(evidence, Mapping)
                    or not is_utc_timestamp(reconciliation.get("timestamp_utc"))
                    or not isinstance(record, Mapping)
                    or record.get("job_id") != reconciliation.get("job_id")
                    or record.get("status") != reconciliation.get("final_status")
                    or any(
                        record_reconciliation.get(key) != reconciliation.get(key)
                        for key in (
                            "job_id",
                            "previous_status",
                            "final_status",
                            "evidence_source",
                            "evidence_sha256",
                            "reason",
                            "reviewer",
                            "timestamp_utc",
                        )
                    )
                    or reconciliation.get("job_id") != evidence.get("job_id")
                    or reconciliation.get("final_status")
                    != evidence.get("final_status")
                    or reconciliation.get("evidence_sha256")
                    != evidence_hash
                    or not str(reconciliation.get("evidence_source", "")).strip()
                    or not str(reconciliation.get("reason", "")).strip()
                    or not str(reconciliation.get("reviewer", "")).strip()
                ):
                    raise PilotPreflightError(
                        "A job reconciliation event has incomplete or invalid evidence"
                    )
            previous_hash = event_hash
        return events

    def _verify_ledger(self) -> None:
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PilotPreflightError(
                "Pilot ledger manifest is unreadable; submissions are blocked"
            ) from exc
        if manifest.get("experiment_id") != PILOT_EXPERIMENT_ID:
            raise PilotPreflightError("Pilot ledger identity does not match the protocol")
        events = self._read_events_locked()
        expected_head = events[-1]["event_sha256"] if events else None
        if (
            manifest.get("event_count") != len(events)
            or manifest.get("events_head_sha256") != expected_head
        ):
            raise PilotPreflightError(
                "Pilot ledger manifest does not match its event log; submissions are blocked"
            )
        if not events or events[0].get("event_type") != "ledger_initialized":
            raise PilotPreflightError("Pilot ledger initialization event is missing")
        initialization = events[0].get("payload", {})
        if (
            manifest.get("history_status") != initialization.get("history_status")
            or manifest.get("history_provenance")
            != initialization.get("history_provenance")
        ):
            raise PilotPreflightError(
                "Pilot ledger history attestation differs from its immutable initialization event"
            )
        expected_caps = {
            "max_qpu_jobs": int(load_protocol()["resource_budget"]["max_qpu_jobs"]),
            "max_total_qpu_shots": int(
                load_protocol()["resource_budget"]["max_total_qpu_shots"]
            ),
            "canary_max_jobs": CANARY_MAX_JOBS,
            "canary_max_pubs": CANARY_MAX_PUBS,
            "canary_max_shots": CANARY_MAX_SHOTS,
        }
        if manifest.get("budget_caps") != expected_caps:
            raise PilotPreflightError(
                "Pilot ledger budget caps differ from the immutable protocol limits"
            )

    def _append_event_locked(self, event_type: str, payload: Mapping[str, Any]) -> None:
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        events = self._read_events_locked()
        previous_hash = events[-1]["event_sha256"] if events else None
        event = {
            "sequence": len(events) + 1,
            "timestamp": utc_now(),
            "event_type": event_type,
            "previous_event_sha256": previous_hash,
            "payload": dict(payload),
        }
        event["event_sha256"] = canonical_json_sha256(event)
        with self.events_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False, default=_json_default))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        manifest["event_count"] = event["sequence"]
        manifest["events_head_sha256"] = event["event_sha256"]
        _atomic_json(self.manifest_path, manifest)

    def _exceptional_canary_authorizations_locked(self) -> dict[str, dict[str, Any]]:
        authorizations: dict[str, dict[str, Any]] = {}
        for event in self._read_events_locked():
            if event.get("event_type") != "exceptional_canary_authorized":
                continue
            payload = event.get("payload", {})
            authorization_id = payload.get("authorization_id")
            if (
                not isinstance(authorization_id, str)
                or not authorization_id
                or authorization_id in authorizations
                or payload.get("scope") != CANARY_EXCEPTION_SCOPE
                or not isinstance(payload.get("record_id"), str)
                or not isinstance(payload.get("run_id"), str)
                or not isinstance(payload.get("authorized_by"), str)
                or not payload["authorized_by"].strip()
                or not is_utc_timestamp(payload.get("authorized_at"))
            ):
                raise PilotPreflightError(
                    "Exceptional Canary authorization event is incomplete or invalid"
                )
            authorizations[authorization_id] = payload
        if len(authorizations) > CANARY_MAX_JOBS:
            raise PilotPreflightError(
                "The exceptional Canary authorization has already been consumed"
            )
        return authorizations

    def _records_locked(self) -> list[dict[str, Any]]:
        events = self._read_events_locked()
        exceptional_authorizations = self._exceptional_canary_authorizations_locked()
        records_by_id: dict[str, dict[str, Any]] = {}
        previous_statuses: dict[str, str] = {}
        for event in events:
            payload = event.get("payload", {})
            record = payload.get("record")
            if event.get("event_type") == "legacy_record_imported":
                legacy = payload.get("record")
                if isinstance(legacy, dict) and legacy.get("record_id"):
                    record = legacy
            if isinstance(record, dict) and record.get("record_id"):
                record_id = str(record["record_id"])
                exception_id = record.get("exceptional_canary_authorization_id")
                if exception_id is not None:
                    authorization = exceptional_authorizations.get(exception_id)
                    if (
                        authorization is None
                        or authorization.get("record_id") != record_id
                        or authorization.get("run_id") != record.get("run_id")
                        or record.get("experiment_id") != PILOT_EXPERIMENT_ID
                        or record.get("phase") != "canary"
                        or record.get("backend") != "ibm_marrakesh"
                        or record.get("logical_qubits") != 8
                        or record.get("physical_layout")
                        != CANARY_EXCEPTION_SCOPE["physical_layout"]
                        or record.get("pubs") != CANARY_MAX_PUBS
                        or record.get("shots") != CANARY_MAX_SHOTS
                    ):
                        raise PilotPreflightError(
                            "Exceptional Canary record does not match its authorization"
                        )
                status = record.get("status")
                if status not in JOB_STATES:
                    raise PilotPreflightError(
                        "Pilot job record has an unknown state; submissions are blocked"
                    )
                previous_status = previous_statuses.get(record_id)
                previous_record = records_by_id.get(record_id)
                event_type = event.get("event_type")
                if previous_status is None:
                    if event_type == "job_record_created" and status != "submission_intent":
                        raise PilotPreflightError(
                            "A new job record must begin in submission_intent"
                        )
                    if event_type not in {"job_record_created", "legacy_record_imported"}:
                        raise PilotPreflightError(
                            "Pilot job state history has no valid initial record"
                        )
                elif status != previous_status:
                    if event_type == "job_record_updated":
                        if status not in JOB_UPDATE_TRANSITIONS[previous_status]:
                            raise PilotPreflightError(
                                "Invalid ordinary job state transition in the ledger"
                            )
                    elif event_type == "job_evaluation_completed":
                        if (
                            status != "completed"
                            or previous_status
                            not in {"submitted", "evaluation_incomplete"}
                        ):
                            raise PilotPreflightError(
                                "Invalid successful job finalization transition"
                            )
                    elif event_type == "job_reconciled":
                        reconciliation = payload.get("reconciliation", {})
                        if (
                            previous_status not in JOB_RECONCILABLE_STATES
                            or status not in JOB_TERMINAL_STATES
                            or reconciliation.get("previous_status")
                            != previous_status
                            or reconciliation.get("final_status") != status
                        ):
                            raise PilotPreflightError(
                                "Invalid reconciled job state transition"
                            )
                    else:
                        raise PilotPreflightError(
                            "Job state changed outside an authorized transition event"
                        )
                if previous_record is not None:
                    keys = set(previous_record) | set(record)
                    for key in keys:
                        if previous_record.get(key) == record.get(key):
                            continue
                        if key == "status":
                            continue
                        if key == "job_id":
                            if not (
                                event_type == "job_record_updated"
                                and previous_record.get("job_id") is None
                                and isinstance(record.get("job_id"), str)
                                and previous_status == "submission_intent"
                                and status == "submitted"
                            ):
                                raise PilotPreflightError(
                                    "Persisted job ID changed outside the submitted transition"
                                )
                            continue
                        if key in {"result_sha256", "result_file"}:
                            if not (
                                event_type == "job_record_updated"
                                and previous_record.get(key) is None
                                and record.get(key)
                                and previous_status == "submitted"
                                and status == "evaluation_incomplete"
                            ):
                                raise PilotPreflightError(
                                    "Persisted result hash or path changed outside result capture"
                                )
                            continue
                        if key == "submitted_circuit_sha256":
                            new_hash = record.get(key)
                            if not (
                                event_type == "job_record_updated"
                                and previous_record.get(key) is None
                                and isinstance(new_hash, str)
                                and len(new_hash) == 64
                                and all(
                                    character in "0123456789abcdef"
                                    for character in new_hash
                                )
                                and previous_status == "submission_intent"
                                and status == "submission_intent"
                                and record.get(
                                    "exceptional_canary_authorization_id"
                                )
                            ):
                                raise PilotPreflightError(
                                    "Submitted circuit hash changed outside exceptional Canary preflight"
                                )
                            continue
                        if key in JOB_MUTABLE_FIELDS:
                            if event_type not in {
                                "job_record_updated",
                                "job_evaluation_completed",
                            }:
                                raise PilotPreflightError(
                                    "Mutable job metadata changed outside an update event"
                                )
                            continue
                        if key == "human_acceptance":
                            if event_type != "canary_human_accepted":
                                raise PilotPreflightError(
                                    "Human acceptance changed outside its dedicated event"
                                )
                            continue
                        if key == "reconciliation":
                            if event_type != "job_reconciled":
                                raise PilotPreflightError(
                                    "Reconciliation changed outside its dedicated event"
                                )
                            continue
                        raise PilotPreflightError(
                            f"Immutable job field changed in ledger history: {key}"
                        )
                previous_statuses[record_id] = str(status)
                records_by_id[record_id] = record

        if sum(
            record.get("exceptional_canary_authorization_id") is not None
            for record in records_by_id.values()
        ) > CANARY_MAX_JOBS:
            raise PilotPreflightError(
                "More than one exceptional Canary record exists"
            )
        disk_records = {}
        for path in self._record_paths():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PilotPreflightError(
                    "A pilot job record is unreadable; submissions are blocked"
                ) from exc
            record_id = str(record.get("record_id", ""))
            if not record_id or record_id in disk_records:
                raise PilotPreflightError(
                    "Pilot ledger contains a duplicate or unidentified job record"
                )
            disk_records[record_id] = record

        if set(disk_records) != set(records_by_id):
            raise PilotPreflightError(
                "Pilot job records do not match the append-only ledger; submissions are blocked"
            )
        for record_id, record in disk_records.items():
            if canonical_json_sha256(record) != canonical_json_sha256(
                records_by_id[record_id]
            ):
                raise PilotPreflightError(
                    "Pilot job snapshot differs from the append-only ledger"
                )
        job_ids = [
            record["job_id"]
            for record in records_by_id.values()
            if record.get("job_id")
        ]
        if len(job_ids) != len(set(job_ids)):
            raise PilotPreflightError(
                "Pilot ledger contains a duplicate Runtime job ID"
            )
        return list(records_by_id.values())

    def require_usage_verified(self) -> None:
        self._verify_ledger()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("history_status") != "verified":
            raise PilotPreflightError(
                "Pilot identity history is usage_unknown; reconcile provenance before submission"
            )

    def ledger_summary(self) -> dict[str, Any]:
        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            records = self._records_locked()
            return {
                "experiment_id": PILOT_EXPERIMENT_ID,
                "history_status": manifest["history_status"],
                "ledger_job_records": len(records),
                "ledger_pubs": sum(int(record.get("pubs", 0)) for record in records),
                "ledger_shots": sum(int(record.get("shots", 0)) for record in records),
                "account_history_consulted": False,
                "unresolved_records": [
                    record["record_id"]
                    for record in records
                    if record.get("status") in self._UNRESOLVED
                ],
                "event_count": manifest["event_count"],
                "events_head_sha256": manifest["events_head_sha256"],
            }

    def require_accepted_canary(self, job_id: str) -> dict[str, Any]:
        if not job_id:
            raise PilotPreflightError("Pilot authorization requires a canary job ID")
        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            self.require_usage_verified()
            records = self._records_locked()
            matching = [
                record
                for record in records
                if record.get("phase") == "canary" and record.get("job_id") == job_id
            ]
            if len(matching) != 1:
                raise PilotPreflightError(
                    "Pilot requires exactly one persisted canary matching the supplied job ID"
                )
            record = matching[0]
            acceptance = record.get("human_acceptance")
            if (
                not self._canary_record_is_complete(record)
                or not acceptance
                or acceptance.get("job_id") != job_id
                or acceptance.get("canary_record_id") != record.get("record_id")
                or acceptance.get("circuit_sha256") != record.get("circuit_sha256")
                or acceptance.get("result_sha256") != record.get("result_sha256")
                or acceptance.get("backend") != record.get("backend")
                or acceptance.get("physical_layout") != record.get("physical_layout")
                or acceptance.get("transpiler_configuration")
                != record.get("transpiler_configuration")
                or not str(acceptance.get("accepted_by", "")).strip()
            ):
                raise PilotPreflightError(
                    "Pilot requires a successful, hashed canary with persisted human acceptance"
                )
            return dict(acceptance)

    def _canary_record_is_complete(self, record: Mapping[str, Any]) -> bool:
        validation = record.get("canary_validation", {})
        result_file = record.get("result_file")
        if not isinstance(result_file, str) or not self._record_result_is_hash_verified(
            record
        ):
            return False
        result_path = (self.directory / result_file).resolve()
        results_root = (self.directory / "results").resolve()
        try:
            result_path.relative_to(results_root)
            if not result_path.is_file():
                return False
            result_rows = json.loads(result_path.read_text(encoding="utf-8"))
        except (ValueError, OSError, json.JSONDecodeError):
            return False
        counts = validation.get("counts", {})
        return bool(
            record.get("phase") == "canary"
            and record.get("status") == "completed"
            and record.get("runtime_status") in {"done", "completed"}
            and record.get("job_id")
            and isinstance(record.get("circuit_sha256"), str)
            and len(record["circuit_sha256"]) == 64
            and record.get("result_sha256")
            and result_rows == [counts]
            and validation.get("valid") is True
            and validation.get("register_names") == ["meas"]
            and validation.get("num_bits") == 8
            and validation.get("num_shots") == CANARY_MAX_SHOTS
            and validation.get("counts_total") == CANARY_MAX_SHOTS
            and isinstance(counts, dict)
            and bool(counts)
            and all(
                isinstance(bitstring, str)
                and len(bitstring) == 8
                and set(bitstring) <= {"0", "1"}
                and isinstance(count, int)
                and not isinstance(count, bool)
                and count > 0
                for bitstring, count in counts.items()
            )
            and sum(counts.values()) == CANARY_MAX_SHOTS
        )

    def accept_canary(self, job_id: str, accepted_by: str) -> dict[str, Any]:
        if not isinstance(accepted_by, str) or not accepted_by.strip():
            raise ValueError("accepted_by must identify the human reviewer")
        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            self.require_usage_verified()
            records = self._records_locked()
            matching = [
                record
                for record in records
                if record.get("phase") == "canary" and record.get("job_id") == job_id
            ]
            if len(matching) != 1:
                raise PilotPreflightError("Canary job ID is not unique in this ledger")
            record = matching[0]
            if not self._canary_record_is_complete(record):
                raise PilotPreflightError(
                    "A failed, ambiguous, or incomplete canary cannot be accepted"
                )
            if record.get("human_acceptance"):
                raise PilotPreflightError("Canary already has a persisted human acceptance")
            acceptance = {
                "canary_record_id": record["record_id"],
                "job_id": job_id,
                "accepted_by": accepted_by.strip(),
                "accepted_at": utc_now(),
                "circuit_sha256": record["circuit_sha256"],
                "result_sha256": record["result_sha256"],
                "backend": record["backend"],
                "physical_layout": record["physical_layout"],
                "transpiler_configuration": record["transpiler_configuration"],
            }
            record["human_acceptance"] = acceptance
            self._append_event_locked(
                "canary_human_accepted",
                {"record": record, "human_acceptance": acceptance},
            )
            _atomic_json(self.directory / f"{record['record_id']}.json", record)
            return acceptance

    def create_intent(
        self,
        record_id: str,
        metadata: Mapping[str, Any],
        *,
        pubs: int,
        shots_per_pub: int,
        circuit_sha256: str,
    ) -> Path:
        with _exclusive_budget_lock(self.directory):
            return self._create_intent_locked(
                record_id,
                metadata,
                pubs=pubs,
                shots_per_pub=shots_per_pub,
                circuit_sha256=circuit_sha256,
            )

    def authorize_exceptional_canary_intent(
        self,
        record_id: str,
        metadata: Mapping[str, Any],
        *,
        pubs: int,
        shots_per_pub: int,
        circuit_sha256: str,
        authorized_by: str,
    ) -> tuple[str, Path]:
        protocol = load_protocol()
        if (
            protocol.get("experiment_id") != PILOT_EXPERIMENT_ID
            or protocol.get("submission_enabled") is not False
            or metadata.get("protocol_hash") != sha256_file(PILOT_PROTOCOL_PATH)
            or metadata.get("source_circuit_sha256") != circuit_sha256
        ):
            raise PilotPreflightError(
                "The exceptional Canary protocol or source circuit does not match the fixed pilot"
            )
        if (
            metadata.get("experiment_id") != PILOT_EXPERIMENT_ID
            or metadata.get("phase") != "canary"
            or metadata.get("backend") != CANARY_EXCEPTION_SCOPE["backend"]
            or metadata.get("logical_qubits") != CANARY_EXCEPTION_SCOPE["logical_qubits"]
            or metadata.get("physical_layout")
            != CANARY_EXCEPTION_SCOPE["physical_layout"]
            or pubs != CANARY_MAX_PUBS
            or shots_per_pub != CANARY_MAX_SHOTS
            or not isinstance(authorized_by, str)
            or not authorized_by.strip()
            or not record_id
            or record_id != f"{metadata.get('run_id')}-job-0001"
            or len(circuit_sha256) != 64
            or any(character not in "0123456789abcdef" for character in circuit_sha256)
        ):
            raise PilotPreflightError(
                "Exceptional authorization does not match the fixed one-job Canary scope"
            )

        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest.get("history_status") != "usage_unknown":
                raise PilotPreflightError(
                    "Exceptional Canary authorization requires history_status=usage_unknown"
                )
            existing_records = self._records_locked()
            if existing_records or self._exceptional_canary_authorizations_locked():
                raise PilotPreflightError(
                    "The one-shot exceptional Canary authorization is already consumed"
                )
            authorization_id = uuid.uuid4().hex
            authorization = {
                "authorization_id": authorization_id,
                "record_id": record_id,
                "run_id": str(metadata["run_id"]),
                "authorized_by": authorized_by.strip(),
                "authorized_at": utc_now(),
                "scope": dict(CANARY_EXCEPTION_SCOPE),
            }
            self._append_event_locked(
                "exceptional_canary_authorized", authorization
            )
            record_path = self._create_intent_locked(
                record_id,
                metadata,
                pubs=pubs,
                shots_per_pub=shots_per_pub,
                circuit_sha256=circuit_sha256,
                exceptional_canary_authorization_id=authorization_id,
            )
            return authorization_id, record_path

    def validate_exceptional_canary_intent(
        self,
        path: Path,
        *,
        authorization_id: str,
        metadata: Mapping[str, Any],
        pubs: int,
        shots_per_pub: int,
        circuit_sha256: str,
    ) -> None:
        if path.parent.resolve() != self.directory.resolve():
            raise PilotPreflightError("Exceptional Canary intent is not owned by this store")
        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            records = {
                record["record_id"]: record for record in self._records_locked()
            }
            record = records.get(path.stem)
            if (
                record is None
                or not path.is_file()
                or record.get("status") != "submission_intent"
                or record.get("job_id") is not None
                or record.get("exceptional_canary_authorization_id") != authorization_id
                or metadata.get("exceptional_canary_authorization_id")
                != authorization_id
                or record.get("run_id") != metadata.get("run_id")
                or record.get("experiment_id") != PILOT_EXPERIMENT_ID
                or record.get("phase") != "canary"
                or record.get("backend") != CANARY_EXCEPTION_SCOPE["backend"]
                or record.get("physical_layout")
                != CANARY_EXCEPTION_SCOPE["physical_layout"]
                or record.get("pubs") != pubs
                or record.get("shots_per_pub") != shots_per_pub
                or record.get("shots") != pubs * shots_per_pub
                or not isinstance(circuit_sha256, str)
                or len(circuit_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in circuit_sha256
                )
                or record.get("circuit_sha256")
                != metadata.get("source_circuit_sha256")
            ):
                raise PilotPreflightError(
                    "Exceptional Canary intent is absent, consumed, or incompatible"
                )

    def _create_intent_locked(
        self,
        record_id: str,
        metadata: Mapping[str, Any],
        *,
        pubs: int,
        shots_per_pub: int,
        circuit_sha256: str,
        exceptional_canary_authorization_id: Optional[str] = None,
    ) -> Path:
        if not record_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in record_id):
            raise ValueError("record_id contains unsafe filename characters")
        self._verify_ledger()
        phase = metadata.get("phase")
        if metadata.get("experiment_id") == PILOT_EXPERIMENT_ID:
            if exceptional_canary_authorization_id is None:
                self.require_usage_verified()
            else:
                authorizations = self._exceptional_canary_authorizations_locked()
                authorization = authorizations.get(
                    exceptional_canary_authorization_id
                )
                if (
                    authorization is None
                    or authorization.get("record_id") != record_id
                    or authorization.get("run_id")
                    != metadata.get("submission_authorization_run_id")
                    or metadata.get("phase") != "canary"
                ):
                    raise PilotPreflightError(
                        "Exceptional Canary authorization is missing or incompatible"
                    )
        existing_records = self._records_locked()
        if any(record.get("status") in self._UNRESOLVED for record in existing_records):
            raise PilotPreflightError(
                "An unresolved QPU submission record exists; reconcile it before submitting"
            )
        if metadata.get("experiment_id") == SCALING_EXPERIMENT_ID:
            _validate_scaling_job_intent(
                self,
                metadata,
                pubs=pubs,
                shots_per_pub=shots_per_pub,
                existing_records=existing_records,
            )
        path = self.directory / f"{record_id}.json"
        if path.exists() or any(
            record.get("record_id") == record_id for record in existing_records
        ):
            raise PilotPreflightError(
                "This submission record already exists; automatic resubmission is blocked"
            )
        required = (
            "run_id",
            "experiment_id",
            "protocol_hash",
            "dataset_hashes",
            "dataset_provenance",
            "pca_hash",
            "parameter_hash",
            "logical_qubits",
            "backend",
            "physical_layout",
            "transpiler_configuration",
            "optimizer_state",
            "random_seed",
            "sampling_policy",
            "calibration_metadata",
        )
        missing = [key for key in required if key not in metadata]
        if missing:
            raise PilotPreflightError(f"Job metadata is missing fields: {missing}")
        next_shots = int(pubs) * int(shots_per_pub)
        phase = metadata.get("phase")
        if metadata.get("experiment_id") == PILOT_EXPERIMENT_ID and phase == "canary":
            canary_records = [
                record
                for record in existing_records
                if record.get("experiment_id") == PILOT_EXPERIMENT_ID
                and record.get("phase") == "canary"
            ]
            if canary_records:
                raise PilotBudgetError("Canary hard limit is one job per experiment identity")
            if pubs != CANARY_MAX_PUBS or shots_per_pub != CANARY_MAX_SHOTS:
                raise PilotBudgetError(
                    "Canary hard limit is one PUB and exactly 64 shots"
                )
        if metadata.get("experiment_id") == PILOT_EXPERIMENT_ID and phase not in {
            "canary",
            "pilot",
            None,
        }:
            raise PilotPreflightError("Pilot job phase must be canary or pilot")
        if (
            metadata.get("experiment_id") == PILOT_EXPERIMENT_ID
            and phase != "canary"
        ):
            protocol = load_protocol()
            optimizer_state = metadata.get("optimizer_state", {})
            evaluation_role = optimizer_state.get("evaluation_role")
            sampling_policy = metadata.get("sampling_policy", {})
            if evaluation_role in {"spsa_plus", "spsa_minus", "fixed_reference"}:
                step = int(optimizer_state.get("step", 0))
                if not 1 <= step <= int(
                    protocol["resource_budget"]["max_optimization_steps"]
                ):
                    raise PilotBudgetError("Hardware SPSA step exceeds the pilot limit")
                if evaluation_role == "spsa_plus":
                    plus_count = sum(
                        record.get("experiment_id") == PILOT_EXPERIMENT_ID
                        and record.get("optimizer_state", {}).get("evaluation_role")
                        == "spsa_plus"
                        for record in existing_records
                    )
                    if plus_count >= int(
                        protocol["resource_budget"]["max_optimization_steps"]
                    ):
                        raise PilotBudgetError(
                            "Cumulative Hardware SPSA step budget exceeded"
                        )
                same_step_roles = {
                    record.get("optimizer_state", {}).get("evaluation_role")
                    for record in existing_records
                    if record.get("experiment_id") == PILOT_EXPERIMENT_ID
                    and record.get("run_id") == metadata.get("run_id")
                    and int(record.get("optimizer_state", {}).get("step", 0)) == step
                }
                run_roles_by_step: dict[int, set[Any]] = {}
                for record in existing_records:
                    state = record.get("optimizer_state", {})
                    if (
                        record.get("experiment_id") == PILOT_EXPERIMENT_ID
                        and record.get("run_id") == metadata.get("run_id")
                        and state.get("evaluation_role")
                        in {"spsa_plus", "spsa_minus", "fixed_reference"}
                    ):
                        recorded_step = int(state.get("step", 0))
                        run_roles_by_step.setdefault(recorded_step, set()).add(
                            state["evaluation_role"]
                        )
                if evaluation_role == "spsa_plus":
                    expected_step = 1
                    reference_every = int(
                        protocol["hardware_spsa"]["reference_every"]
                    )
                    while True:
                        completed_roles = run_roles_by_step.get(expected_step, set())
                        step_complete = {"spsa_plus", "spsa_minus"}.issubset(
                            completed_roles
                        )
                        reference_complete = (
                            not reference_every
                            or expected_step % reference_every != 0
                            or "fixed_reference" in completed_roles
                        )
                        if not step_complete or not reference_complete:
                            break
                        expected_step += 1
                    if step != expected_step:
                        raise PilotPreflightError(
                            "SPSA plus evaluations must follow completed steps in order"
                        )
                if evaluation_role in same_step_roles:
                    raise PilotPreflightError(
                        "This SPSA evaluation role is already recorded for the step"
                    )
                if evaluation_role == "spsa_minus" and "spsa_plus" not in same_step_roles:
                    raise PilotPreflightError("SPSA minus requires its plus evaluation")
                if evaluation_role == "fixed_reference":
                    reference_every = int(
                        protocol["hardware_spsa"]["reference_every"]
                    )
                    if (
                        not reference_every
                        or step % reference_every
                        or not {"spsa_plus", "spsa_minus"}.issubset(same_step_roles)
                    ):
                        raise PilotPreflightError(
                            "Reference evaluation is not valid for this SPSA step"
                        )
            elif sampling_policy.get("split") in {"validation", "final_test"}:
                examples = int(metadata.get("validation_examples", 0))
                if examples < 1:
                    raise PilotPreflightError(
                        "Pilot validation metadata must record its example count"
                    )
                recorded_examples = sum(
                    int(record.get("validation_examples", 0))
                    for record in existing_records
                    if record.get("experiment_id") == PILOT_EXPERIMENT_ID
                )
                if recorded_examples + examples > int(
                    protocol["resource_budget"]["max_validation_examples"]
                ):
                    raise PilotBudgetError(
                        "Cumulative hardware validation example budget exceeded"
                    )
            else:
                raise PilotPreflightError(
                    "Pilot submission has an unsupported evaluation role"
                )
        if self.max_jobs is not None and len(existing_records) + 1 > self.max_jobs:
            raise PilotBudgetError(
                f"QPU job budget exceeded: {len(existing_records) + 1}>{self.max_jobs}"
            )
        recorded_pubs = sum(int(record.get("pubs", 0)) for record in existing_records)
        if self.max_pubs is not None and recorded_pubs + int(pubs) > self.max_pubs:
            raise PilotBudgetError(
                f"QPU PUB budget exceeded: {recorded_pubs + int(pubs)}>{self.max_pubs}"
            )
        recorded_shots = sum(int(record.get("shots", 0)) for record in existing_records)
        if self.max_shots is not None and recorded_shots + next_shots > self.max_shots:
            raise PilotBudgetError(
                f"QPU shot budget exceeded: {recorded_shots + next_shots}>{self.max_shots}"
            )
        record = {
            **dict(metadata),
            "record_id": record_id,
            "status": "submission_intent",
            "job_id": None,
            "submission_time": utc_now(),
            "completion_time": None,
            "pubs": int(pubs),
            "circuits": int(pubs),
            "shots_per_pub": int(shots_per_pub),
            "shots": next_shots,
            "circuit_sha256": circuit_sha256,
            "exceptional_canary_authorization_id": exceptional_canary_authorization_id,
            "result_sha256": None,
            "qpu_seconds": None,
            "resource_units": None,
            "failure_type": None,
        }
        self._append_event_locked("job_record_created", {"record": record})
        _atomic_json(path, record)
        return path

    def check_budget(
        self,
        additional_jobs: int,
        additional_shots: int,
        additional_pubs: int = 0,
        *,
        phase: Optional[str] = None,
    ) -> dict[str, int]:
        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            self.require_usage_verified()
            records = self._records_locked()
            if any(record.get("status") in self._UNRESOLVED for record in records):
                raise PilotPreflightError(
                    "An unresolved QPU submission record exists; reconcile it before continuing"
                )
            if phase == "canary":
                if any(record.get("phase") == "canary" for record in records):
                    raise PilotBudgetError(
                        "Canary hard limit is one job per experiment identity"
                    )
                if (
                    additional_jobs != CANARY_MAX_JOBS
                    or additional_pubs != CANARY_MAX_PUBS
                    or additional_shots != CANARY_MAX_SHOTS
                ):
                    raise PilotBudgetError(
                        "Canary reservation is limited to one PUB and exactly 64 shots"
                    )
            total_jobs = len(records) + int(additional_jobs)
            total_shots = sum(int(record.get("shots", 0)) for record in records)
            total_shots += int(additional_shots)
            if self.max_jobs is not None and total_jobs > self.max_jobs:
                raise PilotBudgetError(
                    f"QPU job budget exceeded: {total_jobs}>{self.max_jobs}"
                )
            if self.max_shots is not None and total_shots > self.max_shots:
                raise PilotBudgetError(
                    f"QPU shot budget exceeded: {total_shots}>{self.max_shots}"
                )
            total_pubs = sum(int(record.get("pubs", 0)) for record in records)
            total_pubs += int(additional_pubs)
            if self.max_pubs is not None and total_pubs > self.max_pubs:
                raise PilotBudgetError(
                    f"QPU PUB budget exceeded: {total_pubs}>{self.max_pubs}"
                )
            return {
                "jobs": total_jobs,
                "pubs": total_pubs,
                "shots": total_shots,
            }

    def save_result(self, record_path: Path, data: bytes) -> str:
        if record_path.parent.resolve() != self.directory.resolve():
            raise PilotPreflightError("Job record path is not owned by this store")
        results_dir = self.directory / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        result_path = results_dir / f"{record_path.stem}.json"
        try:
            with result_path.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as exc:
            raise PilotPreflightError(
                "Immutable result artifact already exists; overwriting is blocked"
            ) from exc
        return str(result_path.relative_to(self.directory))

    def _record_result_is_hash_verified(self, record: Mapping[str, Any]) -> bool:
        result_file = record.get("result_file")
        result_hash = record.get("result_sha256")
        if not isinstance(result_file, str) or not isinstance(result_hash, str):
            return False
        if Path(result_file).as_posix() != (
            Path("results") / f"{record.get('record_id')}.json"
        ).as_posix():
            return False
        result_path = (self.directory / result_file).resolve()
        results_root = (self.directory / "results").resolve()
        try:
            result_path.relative_to(results_root)
            return result_path.is_file() and sha256_file(result_path) == result_hash
        except (OSError, ValueError):
            return False

    def _record_has_completion_evidence(self, record: Mapping[str, Any]) -> bool:
        if not self._record_result_is_hash_verified(record):
            return False
        if record.get("experiment_id") != PILOT_EXPERIMENT_ID:
            return True
        if record.get("phase") == "canary":
            candidate = {**record, "status": "completed"}
            return self._canary_record_is_complete(candidate)
        if "evaluation_loss" in record:
            try:
                return bool(np.isfinite(float(record["evaluation_loss"])))
            except (TypeError, ValueError):
                return False
        return bool(record.get("validation_metrics")) and isinstance(
            record.get("validation_metrics"), Mapping
        )

    def finalize_success(
        self, path: Path, updates: Mapping[str, Any]
    ) -> dict[str, Any]:
        if path.parent.resolve() != self.directory.resolve() or not path.is_file():
            raise PilotPreflightError("Job record path is not owned by this store")
        if "status" in updates:
            raise PilotPreflightError(
                "Successful terminal states must be set by the finalization operation"
            )
        if set(updates) - JOB_MUTABLE_FIELDS:
            raise PilotPreflightError(
                "Finalization contains fields outside the job result schema"
            )
        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            records = {
                item["record_id"]: item for item in self._records_locked()
            }
            record_id = path.stem
            if record_id not in records:
                raise PilotPreflightError(
                    "Job record is absent from the append-only ledger"
                )
            record = records[record_id]
            if record.get("status") != "evaluation_incomplete":
                raise PilotPreflightError(
                    "Only an evaluation_incomplete job can be finalized successfully"
                )
            scaling_result_fields = {"spsa_model_updates", "steps_completed"} & set(
                updates
            )
            if scaling_result_fields:
                if (
                    scaling_result_fields
                    != {"spsa_model_updates", "steps_completed"}
                    or updates.get("steps_completed")
                    != record.get("optimizer_state", {}).get("step")
                    or record.get("experiment_id") != SCALING_EXPERIMENT_ID
                    or record.get("phase") != "scaling_training"
                ):
                    raise PilotPreflightError(
                        "SPSA update metadata is valid only when finalizing its scaling step"
                    )
                model_updates = updates.get("spsa_model_updates")
                expected_models = {"QNIM-8", "QNIM-12", "QNIM-16", "QNIM-20"}
                if (
                    not isinstance(model_updates, Mapping)
                    or set(model_updates) != expected_models
                ):
                    raise PilotPreflightError(
                        "A scaling step must finalize updates for all four independent models"
                    )
                for model_update in model_updates.values():
                    if not isinstance(model_update, Mapping):
                        raise PilotPreflightError(
                            "A scaling model update must be a JSON object"
                        )
                    try:
                        losses_are_finite = np.isfinite(
                            float(model_update.get("loss_plus", np.nan))
                        ) and np.isfinite(float(model_update.get("loss_minus", np.nan)))
                    except (TypeError, ValueError):
                        losses_are_finite = False
                    if (
                        not losses_are_finite
                        or model_update.get("steps_completed")
                        != updates.get("steps_completed")
                        or any(
                            not isinstance(model_update.get(key), str)
                            or len(model_update[key]) != 64
                            or any(
                                character not in "0123456789abcdef"
                                for character in model_update[key]
                            )
                            for key in (
                                "spsa_delta_sha256",
                                "updated_parameters_sha256",
                            )
                        )
                    ):
                        raise PilotPreflightError(
                            "A scaling model update contains invalid losses or hashes"
                        )
            if set(updates) & JOB_IMMUTABLE_FIELDS:
                raise PilotPreflightError(
                    "Finalization cannot change immutable job identity or result fields"
                )
            record.update(dict(updates))
            if not self._record_has_completion_evidence(record):
                raise PilotPreflightError(
                    "Successful finalization requires a hash-verified result and evaluation"
                )
            record["status"] = "completed"
            self._append_event_locked(
                "job_evaluation_completed", {"record": record}
            )
            _atomic_json(path, record)
            return record

    def reconcile_job(
        self,
        job_id: str,
        *,
        final_status: str,
        evidence: Mapping[str, Any],
        evidence_source: str,
        evidence_sha256: str,
        reason: str,
        reviewer: str,
        timestamp_utc: str,
    ) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id.strip():
            raise PilotPreflightError("Reconciliation requires a job ID")
        if final_status not in JOB_TERMINAL_STATES:
            raise PilotPreflightError("Reconciliation requires a terminal final status")
        if not isinstance(evidence, Mapping):
            raise PilotPreflightError("Reconciliation evidence must be a JSON object")
        if (
            evidence.get("job_id") != job_id
            or evidence.get("final_status") != final_status
        ):
            raise PilotPreflightError(
                "Reconciliation evidence does not identify this job and final status"
            )
        try:
            computed_evidence_hash = canonical_json_sha256(evidence)
        except (TypeError, ValueError) as exc:
            raise PilotPreflightError(
                "Reconciliation evidence is not canonical JSON"
            ) from exc
        if evidence_sha256 != computed_evidence_hash:
            raise PilotPreflightError("Reconciliation evidence hash does not match")
        if not isinstance(evidence_source, str) or not evidence_source.strip():
            raise PilotPreflightError("Reconciliation requires an evidence source")
        if not isinstance(reason, str) or not reason.strip():
            raise PilotPreflightError("Reconciliation requires a reason")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise PilotPreflightError("Reconciliation requires a declared reviewer")
        if not is_utc_timestamp(timestamp_utc):
            raise PilotPreflightError("Reconciliation timestamp must be UTC")

        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            records = {
                item["record_id"]: item for item in self._records_locked()
            }
            matching = [
                (record_id, record)
                for record_id, record in records.items()
                if record.get("job_id") == job_id
            ]
            if len(matching) != 1:
                raise PilotPreflightError(
                    "Reconciliation job ID must match exactly one persisted job"
                )
            record_id, record = matching[0]
            previous_status = record.get("status")
            if previous_status not in JOB_RECONCILABLE_STATES:
                raise PilotPreflightError(
                    "Only an unresolved, unreconciled job can be reconciled"
                )
            reconciled = {**record, "status": final_status}
            if final_status == "completed" and not self._record_has_completion_evidence(
                reconciled
            ):
                raise PilotPreflightError(
                    "A completed reconciliation requires a hash-verified result and evaluation"
                )
            reconciliation = {
                "job_id": job_id,
                "previous_status": previous_status,
                "final_status": final_status,
                "evidence": dict(evidence),
                "evidence_source": evidence_source.strip(),
                "evidence_sha256": computed_evidence_hash,
                "reason": reason.strip(),
                "reviewer": reviewer.strip(),
                "timestamp_utc": timestamp_utc,
            }
            reconciled["reconciliation"] = {
                key: value
                for key, value in reconciliation.items()
                if key != "evidence"
            }
            self._append_event_locked(
                "job_reconciled",
                {"record": reconciled, "reconciliation": reconciliation},
            )
            path = self.directory / f"{record_id}.json"
            _atomic_json(path, reconciled)
            return reconciled

    def update(self, path: Path, updates: Mapping[str, Any]) -> None:
        if path.parent.resolve() != self.directory.resolve() or not path.is_file():
            raise PilotPreflightError("Job record path is not owned by this store")
        with _exclusive_budget_lock(self.directory):
            self._verify_ledger()
            records = {
                item["record_id"]: item for item in self._records_locked()
            }
            record_id = path.stem
            if record_id not in records:
                raise PilotPreflightError(
                    "Job record is absent from the append-only ledger"
                )
            record = records[record_id]
            current_status = record.get("status")
            next_status = updates.get("status", current_status)
            if current_status not in JOB_STATES or next_status not in JOB_STATES:
                raise PilotPreflightError("Job update contains an unknown state")
            if current_status in JOB_TERMINAL_STATES:
                raise PilotPreflightError(
                    "Terminal job records are immutable outside acceptance/reconciliation"
                )
            if set(updates) - JOB_MUTABLE_FIELDS:
                raise PilotPreflightError(
                    "Job update contains fields outside the mutable job schema"
                )
            if set(updates) & {"spsa_model_updates", "steps_completed"}:
                raise PilotPreflightError(
                    "Scaling step results must use successful finalization"
                )
            if next_status != current_status and next_status not in JOB_UPDATE_TRANSITIONS[
                current_status
            ]:
                raise PilotPreflightError(
                    "Invalid job state transition; use finalization or reconciliation"
                )
            if set(updates) & {"human_acceptance", "reconciliation"}:
                raise PilotPreflightError(
                    "Acceptance and reconciliation require their dedicated operations"
                )
            for key in JOB_IMMUTABLE_FIELDS & set(updates):
                if updates[key] == record.get(key):
                    continue
                if key in {"result_sha256", "result_file"} and (
                    record.get(key) is None
                    and updates[key]
                    and next_status == "evaluation_incomplete"
                    and "result_sha256" in updates
                    and "result_file" in updates
                ):
                    continue
                raise PilotPreflightError(
                    f"Job update cannot change immutable field {key}"
                )
            if "job_id" in updates:
                new_job_id = updates["job_id"]
                if not (
                    current_status == "submission_intent"
                    and next_status == "submitted"
                    and record.get("job_id") is None
                    and isinstance(new_job_id, str)
                    and new_job_id.strip()
                ):
                    raise PilotPreflightError(
                        "A job ID may only be persisted once with the submitted transition"
                    )
                if any(
                    item.get("job_id") == new_job_id
                    for item in records.values()
                ):
                    raise PilotPreflightError(
                        "Runtime job ID is already recorded in this ledger"
                    )
            if "submitted_circuit_sha256" in updates:
                submitted_hash = updates["submitted_circuit_sha256"]
                if not (
                    current_status == "submission_intent"
                    and record.get("exceptional_canary_authorization_id")
                    and record.get("submitted_circuit_sha256") is None
                    and isinstance(submitted_hash, str)
                    and len(submitted_hash) == 64
                    and all(
                        character in "0123456789abcdef"
                        for character in submitted_hash
                    )
                ):
                    raise PilotPreflightError(
                        "Submitted circuit hash may be persisted once before the exceptional Canary run"
                    )
            if (
                next_status == "submitted"
                and current_status != "submitted"
                and not updates.get("job_id")
            ):
                raise PilotPreflightError(
                    "The submitted transition requires a persisted job ID"
                )
            record.update(dict(updates))
            if next_status == "evaluation_incomplete" and not self._record_result_is_hash_verified(
                record
            ):
                raise PilotPreflightError(
                    "An evaluation_incomplete state requires a hash-verified result"
                )
            self._append_event_locked("job_record_updated", {"record": record})
            _atomic_json(path, record)


def _hash_pub_circuits(pubs: Sequence[Any]) -> str:
    import qiskit.qpy

    output = io.BytesIO()
    for pub in pubs:
        circuit = pub[0] if isinstance(pub, (tuple, list)) else pub
        qiskit.qpy.dump(circuit, output)
    return hashlib.sha256(output.getvalue()).hexdigest()


def _result_bytes(result: Any) -> bytes:
    if isinstance(result, (dict, list, tuple, str, int, float, bool)):
        return json.dumps(
            result, sort_keys=True, separators=(",", ":"), allow_nan=False,
            default=_json_default,
        ).encode("utf-8")
    rows = []
    for pub_result in result:
        measurement = getattr(getattr(pub_result, "data", None), "meas", None)
        get_counts = getattr(measurement, "get_counts", None)
        if not callable(get_counts):
            raise TypeError("Sampler result does not expose measurement counts")
        counts = get_counts()
        rows.append({str(key): int(value) for key, value in sorted(counts.items())})
    return json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


class _DurableJob:
    def __init__(
        self,
        job: Any,
        store: DurableJobRecordStore,
        record_path: Path,
        *,
        defer_success_finalization: bool = False,
    ):
        self._job = job
        self._store = store
        self._record_path = record_path
        self._defer_success_finalization = defer_success_finalization

    def job_id(self) -> str:
        return str(self._job.job_id())

    def metrics(self) -> Any:
        return self._job.metrics()

    def status(self) -> Any:
        return self._job.status()

    def update_tags(self, tags: list[str]) -> list[str]:
        update_tags = getattr(self._job, "update_tags", None)
        if not callable(update_tags):
            raise PilotPreflightError("Runtime job does not support tag updates")
        runtime_tags = update_tags(tags)
        self._store.update(self._record_path, {"runtime_tags": list(runtime_tags)})
        return list(runtime_tags)

    def result(self) -> Any:
        try:
            result = self._job.result()
        except Exception as exc:
            runtime_status = None
            try:
                runtime_status = str(self._job.status()).lower().split(".")[-1]
            except Exception:
                pass
            self._store.update(
                self._record_path,
                {
                    "status": "completion_unknown",
                    "completion_time": utc_now(),
                    "failure_type": type(exc).__name__,
                    "runtime_reported_status": runtime_status,
                },
            )
            raise

        try:
            result_data = _result_bytes(result)
            result_hash = hashlib.sha256(result_data).hexdigest()
            result_file = self._store.save_result(self._record_path, result_data)
        except Exception as exc:
            self._store.update(
                self._record_path,
                {
                    "status": "completed_unhashed",
                    "completion_time": utc_now(),
                    "failure_type": type(exc).__name__,
                },
            )
            raise

        metrics: dict[str, Any] = {}
        try:
            raw_metrics = self._job.metrics()
            usage = raw_metrics.get("usage", {}) if isinstance(raw_metrics, Mapping) else {}
            metrics["qpu_seconds"] = usage.get(
                "quantum_seconds",
                raw_metrics.get("quantum_seconds") if isinstance(raw_metrics, Mapping) else None,
            )
            metrics["resource_units"] = usage.get(
                "resource_units",
                raw_metrics.get("resource_units") if isinstance(raw_metrics, Mapping) else None,
            )
        except Exception as exc:
            metrics["metrics_unavailable_type"] = type(exc).__name__
        self._store.update(
            self._record_path,
            {
                **metrics,
                "status": "evaluation_incomplete",
                "completion_time": utc_now(),
                "result_sha256": result_hash,
                "result_file": result_file,
            },
        )
        record = json.loads(self._record_path.read_text(encoding="utf-8"))
        if (
            record.get("experiment_id") != PILOT_EXPERIMENT_ID
            and not self._defer_success_finalization
        ):
            self._store.finalize_success(self._record_path, {})
        return result

    def cancel(self) -> Any:
        result = self._job.cancel()
        self._store.update(
            self._record_path,
            {
                "status": "completion_unknown",
                "cancel_requested": True,
                "completion_time": utc_now(),
            },
        )
        return result


def _scaling_authorization_path(metadata: Mapping[str, Any]) -> Path:
    filename = metadata.get("submission_authorization_file")
    if not isinstance(filename, str) or not filename:
        raise PilotPreflightError("Scaling job has no authorization record path")
    relative_path = Path(filename)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise PilotPreflightError("Scaling authorization path is unsafe")
    root = SCALING_PROTOCOL_PATH.parent.resolve()
    authorization_path = (
        SCALING_AUTHORIZATION_PATH.resolve()
        if relative_path == Path("submission_authorization.json")
        else (
            (SCALING_AUTHORIZATION_DIR / relative_path.name).resolve()
            if len(relative_path.parts) == 2
            and relative_path.parts[0] == "submission_authorizations"
            else Path()
        )
    )
    if (
        not authorization_path.is_absolute()
        or root not in authorization_path.parents
        or authorization_path.suffix != ".json"
    ):
        raise PilotPreflightError("Scaling authorization path is outside its experiment")
    return authorization_path


def _validate_scaling_authorization(
    store: DurableJobRecordStore, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    if store.directory.resolve() != SCALING_JOB_RECORD_DIR.resolve():
        raise PilotPreflightError("Scaling jobs must use their dedicated ledger")
    if (
        store.max_jobs != SCALING_MAX_JOBS
        or store.max_pubs != SCALING_MAX_PUBS
        or store.max_shots != SCALING_MAX_SHOTS
    ):
        raise PilotPreflightError("Scaling ledger limits do not match the authorization")
    authorization_path = _scaling_authorization_path(metadata)
    if not authorization_path.is_file():
        raise PilotPreflightError("One-time scaling authorization is missing")
    try:
        authorization = json.loads(
            authorization_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotPreflightError("Scaling authorization record is invalid") from exc

    authorization_hash = authorization.get("authorization_sha256")
    unsigned_authorization = {
        key: value
        for key, value in authorization.items()
        if key != "authorization_sha256"
    }
    expected_hash = hashlib.sha256(
        json.dumps(
            unsigned_authorization,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    scope = authorization.get("scope", {})
    if (
        authorization_hash != expected_hash
        or authorization.get("status") != "authorized_single_run"
        or authorization.get("experiment_id") != SCALING_EXPERIMENT_ID
        or authorization.get("run_id")
        != metadata.get("submission_authorization_run_id")
        or authorization.get("authorization_id")
        != metadata.get("submission_authorization_id")
        or authorization.get("authorization_file")
        != metadata.get("submission_authorization_file")
        or authorization_hash
        != metadata.get("submission_authorization_sha256")
        or authorization.get("protocol_sha256") != sha256_file(SCALING_PROTOCOL_PATH)
        or metadata.get("protocol_hash") != authorization.get("protocol_sha256")
        or authorization.get("authorized_by") != metadata.get("authorized_by")
        or authorization.get("global_history_status") != "usage_unknown"
        or authorization.get("global_history_status_modified") is not False
        or authorization.get("submission_enabled_at_authorization") is not False
        or authorization.get("canary_job_id") != metadata.get("canary_job_id")
        or metadata.get("backend") != authorization.get("backend")
        or metadata.get("instance") != authorization.get("instance")
        or scope
        != {
            "max_new_jobs": SCALING_MAX_JOBS,
            "max_pubs": SCALING_MAX_PUBS,
            "max_shots": SCALING_MAX_SHOTS,
            "allowed_phases": ["scaling_training", "scaling_validation"],
            "test_access": False,
            "simulator": False,
            "automatic_retries": False,
        }
    ):
        raise PilotPreflightError(
            "Scaling job does not match the one-time authorization scope"
        )
    if metadata.get("phase") not in scope["allowed_phases"]:
        raise PilotPreflightError("Scaling job phase is outside the authorized scope")
    _validate_scaling_resume_authorization(metadata, authorization)
    return authorization


def _validate_scaling_resume_authorization(
    metadata: Mapping[str, Any], authorization: Mapping[str, Any]
) -> None:
    resume_path = SCALING_RESUME_AUTHORIZATION_PATH
    metadata_resume_id = metadata.get("submission_authorization_resume_id")
    metadata_resume_hash = metadata.get("submission_authorization_resume_sha256")
    if not metadata_resume_id and not metadata_resume_hash:
        if not resume_path.is_file():
            return
        try:
            previous_resume = json.loads(resume_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PilotPreflightError("Scaling resume authorization is invalid") from exc
        if previous_resume.get("parent_authorization_id") != authorization.get(
            "authorization_id"
        ):
            return
    if not resume_path.is_file():
        if metadata_resume_id or metadata_resume_hash:
            raise PilotPreflightError("Scaling resume authorization is missing")
        return
    try:
        resume = json.loads(resume_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotPreflightError("Scaling resume authorization is invalid") from exc
    resume_hash = resume.get("resume_authorization_sha256")
    unsigned_resume = {
        key: value
        for key, value in resume.items()
        if key != "resume_authorization_sha256"
    }
    expected_hash = hashlib.sha256(
        json.dumps(
            unsigned_resume,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    if (
        resume_hash != expected_hash
        or resume.get("status") != "resume_claimed"
        or resume.get("parent_authorization_id")
        != authorization.get("authorization_id")
        or resume.get("run_id") != authorization.get("run_id")
        or resume.get("experiment_id") != SCALING_EXPERIMENT_ID
        or resume.get("authorized_by") != authorization.get("authorized_by")
        or resume.get("prior_job_records") != 0
        or resume.get("scope") != authorization.get("scope")
        or resume.get("resume_authorization_id") != metadata_resume_id
        or resume_hash != metadata_resume_hash
    ):
        raise PilotPreflightError("Scaling resume authorization does not match this run")


def _validate_scaling_job_intent(
    store: DurableJobRecordStore,
    metadata: Mapping[str, Any],
    *,
    pubs: int,
    shots_per_pub: int,
    existing_records: Sequence[Mapping[str, Any]],
) -> None:
    authorization = _validate_scaling_authorization(store, metadata)
    if metadata.get("submission_authorization_run_id") != authorization["run_id"]:
        raise PilotPreflightError("Scaling run ID differs from its authorization")
    canary_id = authorization["canary_job_id"]
    if metadata.get("canary_job_id") != canary_id:
        raise PilotPreflightError("Scaling job does not identify the authorized Canary")

    scaling_records = [
        record
        for record in existing_records
        if record.get("experiment_id") == SCALING_EXPERIMENT_ID
    ]
    if any(
        record.get("submission_authorization_run_id") != authorization["run_id"]
        for record in scaling_records
    ):
        raise PilotPreflightError("Scaling ledger contains another run identity")

    training = [
        record for record in scaling_records if record.get("phase") == "scaling_training"
    ]
    validation = [
        record
        for record in scaling_records
        if record.get("phase") == "scaling_validation"
    ]
    phase = metadata.get("phase")
    pub_manifest = metadata.get("pub_manifest")
    if not isinstance(pub_manifest, list):
        raise PilotPreflightError("Scaling submission requires a per-PUB manifest")

    if phase == "scaling_training":
        step = int(metadata.get("optimizer_state", {}).get("step", 0))
        if (
            len(training) >= 5
            or step != len(training) + 1
            or validation
            or pubs != 32
            or shots_per_pub != 128
            or len(pub_manifest) != 32
        ):
            raise PilotPreflightError(
                "Training intent is outside the five-step 32-PUB authorization"
            )
        observed: dict[tuple[str, str], list[int]] = {}
        for entry in pub_manifest:
            model_id = entry.get("model_id")
            sign = entry.get("spsa_sign")
            if (
                model_id not in {"QNIM-8", "QNIM-12", "QNIM-16", "QNIM-20"}
                or sign not in {"plus", "minus"}
                or int(entry.get("spsa_step", 0)) != step
                or int(entry.get("shots", 0)) != shots_per_pub
            ):
                raise PilotPreflightError("SPSA PUB manifest contains an invalid entry")
            observed.setdefault((model_id, sign), []).append(
                int(entry.get("example_index", -1))
            )
        expected_keys = {
            (model_id, sign)
            for model_id in ("QNIM-8", "QNIM-12", "QNIM-16", "QNIM-20")
            for sign in ("plus", "minus")
        }
        if set(observed) != expected_keys or any(
            len(indices) != 4 for indices in observed.values()
        ):
            raise PilotPreflightError("SPSA PUB manifest must contain 4 PUBs per model/sign")
        minibatches = {tuple(indices) for indices in observed.values()}
        if len(minibatches) != 1:
            raise PilotPreflightError("SPSA models must use the same four examples per step")
        return

    if phase == "scaling_validation":
        if (
            len(training) != 5
            or {int(record.get("optimizer_state", {}).get("step", 0)) for record in training}
            != {1, 2, 3, 4, 5}
            or any(record.get("status") != "completed" for record in training)
            or pubs != 65
            or shots_per_pub != 128
            or len(pub_manifest) != 65
        ):
            raise PilotPreflightError(
                "Validation requires five completed training steps and 65 PUBs"
            )
        model_id = metadata.get("model_id")
        qubits = {"QNIM-8": 8, "QNIM-12": 12, "QNIM-16": 16, "QNIM-20": 20}
        if model_id not in qubits or any(
            entry.get("model_id") != model_id
            or int(entry.get("logical_qubits", 0)) != qubits[model_id]
            or entry.get("spsa_step") is not None
            or entry.get("spsa_sign") is not None
            or int(entry.get("shots", 0)) != shots_per_pub
            for entry in pub_manifest
        ):
            raise PilotPreflightError("Validation PUB manifest is outside model scope")
        indices = [int(entry.get("example_index", -1)) for entry in pub_manifest]
        if len(set(indices)) != 65 or any(index < 0 for index in indices):
            raise PilotPreflightError("Validation manifest must have 65 unique examples")
        if any(record.get("model_id") == model_id for record in validation):
            raise PilotPreflightError("Validation for this model is already recorded")
        for record in validation:
            previous_indices = [
                int(entry["example_index"]) for entry in record.get("pub_manifest", [])
            ]
            if indices != previous_indices:
                raise PilotPreflightError(
                    "All scaling models must use the same validation examples"
                )
        return

    raise PilotPreflightError("Scaling job phase is outside the authorized scope")


class DurableSampler:
    """Sampler proxy that writes an intent and job ID before awaiting results."""

    def __init__(
        self,
        sampler: Any,
        store: DurableJobRecordStore,
        base_metadata: Mapping[str, Any],
        *,
        circuit_hasher: Callable[[Sequence[Any]], str] = _hash_pub_circuits,
        exceptional_canary_authorization_id: Optional[str] = None,
        precreated_intent_path: Optional[Path] = None,
        defer_success_finalization: bool = False,
        initial_sequence: int = 0,
    ):
        self._sampler = sampler
        self._store = store
        self._base_metadata = dict(base_metadata)
        self._exceptional_canary_authorization_id = (
            exceptional_canary_authorization_id
        )
        self._precreated_intent_path = precreated_intent_path
        self._defer_success_finalization = defer_success_finalization
        if defer_success_finalization and (
            self._base_metadata.get("experiment_id") == PILOT_EXPERIMENT_ID
            or exceptional_canary_authorization_id is not None
        ):
            raise PilotPreflightError(
                "Deferred finalization is restricted to separate experiment identities"
            )
        if (exceptional_canary_authorization_id is None) != (
            precreated_intent_path is None
        ):
            raise PilotPreflightError(
                "Exceptional Canary authorization and precreated intent must be supplied together"
            )
        if exceptional_canary_authorization_id is None:
            validate_pilot_job_context(store, self._base_metadata)
        elif (
            self._base_metadata.get("experiment_id") != PILOT_EXPERIMENT_ID
            or self._base_metadata.get("phase") != "canary"
            or self._base_metadata.get("exceptional_canary_authorization_id")
            != exceptional_canary_authorization_id
        ):
            raise PilotPreflightError(
                "Exceptional authorization cannot be used outside its Canary record"
            )
        if self._base_metadata.get("experiment_id") == SCALING_EXPERIMENT_ID:
            if not defer_success_finalization:
                raise PilotPreflightError(
                    "Scaling jobs require deferred, evidence-based finalization"
                )
            _validate_scaling_authorization(store, self._base_metadata)
        self._circuit_hasher = circuit_hasher
        self._context: Optional[dict[str, Any]] = None
        if initial_sequence < 0:
            raise ValueError("initial_sequence cannot be negative")
        self._sequence = initial_sequence
        self._last_record_path: Optional[Path] = None

    def set_execution_context(self, context: Mapping[str, Any]) -> None:
        self._context = dict(context)

    def update_last_record(self, updates: Mapping[str, Any]) -> None:
        if self._last_record_path is None:
            raise PilotPreflightError("No sampler record is available to update")
        record_updates = dict(updates)
        if "status" in record_updates:
            raise PilotPreflightError(
                "Job status transitions must use a dedicated finalization operation"
            )
        if (
            self._base_metadata.get("experiment_id") == PILOT_EXPERIMENT_ID
            and (
                "evaluation_loss" in record_updates
                or "validation_metrics" in record_updates
                or "canary_validation" in record_updates
            )
        ):
            self._store.finalize_success(self._last_record_path, record_updates)
        else:
            self._store.update(self._last_record_path, record_updates)

    @property
    def last_record_path(self) -> Optional[Path]:
        return self._last_record_path

    def run(self, pubs: Sequence[Any], *, shots: int) -> _DurableJob:
        if self._context is None:
            raise PilotPreflightError("Durable sampler has no optimizer/evaluation context")
        if shots < 1 or not pubs:
            raise ValueError("Sampler submissions require non-empty PUBs and positive shots")
        circuit_hash = self._circuit_hasher(pubs)
        self._sequence += 1
        run_id = str(self._base_metadata["run_id"])
        record_id = f"{run_id}-job-{self._sequence:04d}"
        record_metadata = {**self._base_metadata, **self._context}
        if (
            self._base_metadata.get("experiment_id") == PILOT_EXPERIMENT_ID
            and record_metadata.get("phase") == "canary"
        ):
            if self._exceptional_canary_authorization_id is None:
                validate_pilot_job_context(self._store, record_metadata)
            if len(pubs) != CANARY_MAX_PUBS or shots != CANARY_MAX_SHOTS:
                raise PilotBudgetError(
                    "Canary submission is limited to one PUB and exactly 64 shots"
                )
        elif self._base_metadata.get("experiment_id") == PILOT_EXPERIMENT_ID:
            protocol = load_protocol()
            optimizer_state = record_metadata.get("optimizer_state", {})
            sampling_policy = record_metadata.get("sampling_policy", {})
            evaluation_role = optimizer_state.get("evaluation_role")
            if evaluation_role in {"spsa_plus", "spsa_minus", "fixed_reference"}:
                step = int(optimizer_state.get("step", 0))
                validate_pilot_job_context(
                    self._store,
                    self._base_metadata,
                    optimization_steps=step,
                )
                expected_batch = (
                    protocol["hardware_spsa"]["reference_examples"]
                    if evaluation_role == "fixed_reference"
                    else protocol["hardware_spsa"]["batch_size"]
                )
                sample_indices = sampling_policy.get("sample_indices", ())
                expected_shots = (
                    protocol["hardware_spsa"]["reference_shots"]
                    if evaluation_role == "fixed_reference"
                    else protocol["hardware_spsa"]["shots"]
                )
                if (
                    len(sample_indices) != int(expected_batch)
                    or len(pubs) != int(expected_batch)
                    or shots != int(expected_shots)
                ):
                    raise PilotPreflightError(
                        "Pilot SPSA sample count or shots differ from the protocol"
                    )
            elif sampling_policy.get("split") in {"validation", "final_test"}:
                selected_indices = sampling_policy.get("selected_indices", ())
                record_metadata["validation_examples"] = len(selected_indices)
                expected_scales = protocol["validation"]["zne_scale_factors"]
                scale_factors = sampling_policy.get("zne_scale_factors", [1])
                if (
                    len(pubs) != len(selected_indices) * len(expected_scales)
                    or scale_factors != expected_scales
                    or shots != int(protocol["validation"]["shots"])
                ):
                    raise PilotPreflightError(
                        "Pilot validation circuit count or shots differ from the protocol"
                    )
                validate_pilot_job_context(
                    self._store,
                    self._base_metadata,
                    validation_examples=len(selected_indices),
                )
            else:
                raise PilotPreflightError(
                    "Pilot sampler context must identify SPSA or validation work"
                )
        if self._exceptional_canary_authorization_id is not None:
            if self._precreated_intent_path is None:
                raise PilotPreflightError(
                    "Exceptional Canary is missing its pre-connection intent"
                )
            self._store.validate_exceptional_canary_intent(
                self._precreated_intent_path,
                authorization_id=self._exceptional_canary_authorization_id,
                metadata=record_metadata,
                pubs=len(pubs),
                shots_per_pub=shots,
                circuit_sha256=circuit_hash,
            )
            self._store.update(
                self._precreated_intent_path,
                {"submitted_circuit_sha256": circuit_hash},
            )
            record_path = self._precreated_intent_path
        else:
            record_path = self._store.create_intent(
                record_id,
                record_metadata,
                pubs=len(pubs),
                shots_per_pub=shots,
                circuit_sha256=circuit_hash,
            )
        self._last_record_path = record_path
        try:
            job = self._sampler.run(pubs, shots=shots)
        except Exception as exc:
            self._store.update(
                record_path,
                {
                    "status": "submission_unknown",
                    "failure_type": type(exc).__name__,
                },
            )
            raise
        try:
            job_id = str(job.job_id())
            if not job_id:
                raise RuntimeError("IBM returned an empty job ID")
        except Exception as exc:
            self._store.update(
                record_path,
                {
                    "status": "submission_unknown",
                    "failure_type": type(exc).__name__,
                },
            )
            raise PilotPreflightError(
                "Submission may have reached IBM but its job ID was not persisted; reconcile manually"
            ) from exc
        self._store.update(
            record_path,
            {
                "status": "submitted",
                "job_id": job_id,
                "job_id_persisted_time": utc_now(),
            },
        )
        tracked_job = _DurableJob(
            job,
            self._store,
            record_path,
            defer_success_finalization=self._defer_success_finalization,
        )
        job_tags = record_metadata.get("job_tags", ())
        if (
            record_metadata.get("experiment_id") == "QNIM_IBM_QPU_SCALING_V1"
            and job_tags
        ):
            tracked_job.update_tags([str(tag) for tag in job_tags])
        return tracked_job
