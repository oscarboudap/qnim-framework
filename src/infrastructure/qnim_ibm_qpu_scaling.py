"""Independent, hardware-only orchestration for the QNIM qubit scaling study."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from src.infrastructure.hardware_spsa_optimizer import HardwareSPSAOptimizer
from src.infrastructure.qnim_ibm_qpu_pilot import (
    DurableJobRecordStore,
    DurableSampler,
    PILOT_EXPERIMENT_ID,
    PILOT_JOB_RECORD_DIR,
    PILOT_PROTOCOL_PATH,
    PilotPreflightError,
    SCALING_AUTHORIZATION_PATH,
    SCALING_AUTHORIZATION_DIR,
    SCALING_EXPERIMENT_ID,
    SCALING_JOB_RECORD_DIR,
    SCALING_MAX_JOBS,
    SCALING_MAX_PUBS,
    SCALING_MAX_SHOTS,
    SCALING_PROTOCOL_PATH,
    SCALING_RESUME_AUTHORIZATION_PATH,
    load_protocol,
    parameter_sha256,
    sha256_file,
    validate_connected_layout,
)

def load_scaling_protocol() -> dict[str, Any]:
    try:
        protocol = json.loads(SCALING_PROTOCOL_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PilotPreflightError("Scaling protocol is missing or invalid") from exc
    if protocol.get("experiment_id") != SCALING_EXPERIMENT_ID:
        raise PilotPreflightError("Unexpected scaling experiment identity")
    models = protocol.get("models", [])
    if [model.get("logical_qubits") for model in models] != [8, 12, 16, 20]:
        raise PilotPreflightError("Scaling protocol must contain Q8/Q12/Q16/Q20")
    return protocol


def estimate_scaling_resources(protocol: Mapping[str, Any]) -> dict[str, int]:
    models = protocol["models"]
    spsa = protocol["hardware_spsa"]
    validation = protocol["validation"]
    canary = protocol["canary"]
    model_count = len(models)
    batch_size = int(spsa["batch_size"])
    shots = int(spsa["shots"])
    steps = int(spsa["steps"])
    validation_examples = int(validation["examples"])
    validation_shots = int(validation["shots"])

    training_jobs = steps
    training_pubs = steps * model_count * 2 * batch_size
    training_shots = training_pubs * shots
    validation_jobs = model_count
    validation_pubs = model_count * validation_examples
    validation_total_shots = validation_pubs * validation_shots
    scaling_jobs = training_jobs + validation_jobs
    scaling_pubs = training_pubs + validation_pubs
    scaling_shots = training_shots + validation_total_shots
    totals = {
        "training_jobs": training_jobs,
        "training_pubs": training_pubs,
        "training_shots": training_shots,
        "validation_jobs": validation_jobs,
        "validation_pubs": validation_pubs,
        "validation_shots": validation_total_shots,
        "scaling_jobs": scaling_jobs,
        "scaling_pubs": scaling_pubs,
        "scaling_shots": scaling_shots,
        "total_jobs": scaling_jobs + int(canary["jobs"]),
        "total_pubs": scaling_pubs + int(canary["pubs"]),
        "total_shots": scaling_shots + int(canary["shots"]),
    }
    budget = protocol["resource_budget"]
    expected = {
        "scaling_jobs": int(budget["scaling_jobs"]),
        "scaling_pubs": int(budget["scaling_pubs"]),
        "scaling_shots": int(budget["scaling_shots"]),
        "total_jobs": int(budget["total_jobs_including_canary"]),
        "total_pubs": int(budget["total_pubs_including_canary"]),
        "total_shots": int(budget["total_shots_including_canary"]),
    }
    if any(totals[key] != value for key, value in expected.items()):
        raise PilotPreflightError("Scaling resource budget does not match its protocol")
    if totals["total_jobs"] > int(budget["internal_max_qpu_jobs"]):
        raise PilotPreflightError("Scaling experiment exceeds the internal job budget")
    if totals["total_shots"] > int(budget["internal_max_total_qpu_shots"]):
        raise PilotPreflightError("Scaling experiment exceeds the internal shot budget")
    if spsa.get("reference_evaluation") is not False:
        raise PilotPreflightError(
            "The scaling protocol must explicitly omit the fixed-reference evaluation"
        )
    return totals


def select_stratified_indices(
    labels: np.ndarray, *, examples: int, seed: int
) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Validation labels must be a non-empty vector")
    classes = np.unique(labels)
    if examples % len(classes):
        raise ValueError("Validation examples must divide evenly across classes")
    per_class = examples // len(classes)
    rng = np.random.default_rng(seed)
    selected = []
    for label in classes:
        class_indices = np.flatnonzero(labels == label)
        if len(class_indices) < per_class:
            raise ValueError(f"Validation class {label} has too few examples")
        selected.extend(
            rng.choice(class_indices, size=per_class, replace=False).tolist()
        )
    return np.asarray(selected, dtype=int)


def select_pca_features(features: np.ndarray, input_dimension: int) -> np.ndarray:
    matrix = np.asarray(features)
    if (
        matrix.ndim != 2
        or input_dimension < 1
        or input_dimension > matrix.shape[1]
    ):
        raise ValueError("PCA feature matrix cannot provide the requested dimensions")
    return np.asarray(matrix[:, :input_dimension], dtype=np.float64)


def build_spsa_pub_manifest(
    models: Sequence[Mapping[str, Any]],
    evaluations: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    step: int,
    shots: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    manifest = []
    for model in models:
        model_id = str(model["model_id"])
        for sign in ("plus", "minus"):
            evaluation = evaluations[(model_id, sign)]
            indices = [int(index) for index in evaluation["sample_indices"]]
            if len(indices) != batch_size:
                raise ValueError("SPSA evaluation sample count differs from batch size")
            for example_index in indices:
                manifest.append(
                    {
                        "pub_index": len(manifest),
                        "model_id": model_id,
                        "logical_qubits": int(model["logical_qubits"]),
                        "physical_layout": list(model["physical_layout"]),
                        "spsa_step": step,
                        "spsa_sign": sign,
                        "example_index": example_index,
                        "shots": shots,
                        "parameters_sha256": evaluation["parameters_sha256"],
                        "spsa_seed": int(model["spsa_seed"]),
                    }
                )
    expected = len(models) * 2 * batch_size
    if len(manifest) != expected:
        raise ValueError(f"Expected {expected} training PUBs, got {len(manifest)}")
    return manifest


def build_validation_pub_manifest(
    model: Mapping[str, Any], indices: Sequence[int], *, shots: int
) -> list[dict[str, Any]]:
    return [
        {
            "pub_index": position,
            "model_id": str(model["model_id"]),
            "logical_qubits": int(model["logical_qubits"]),
            "physical_layout": list(model["physical_layout"]),
            "spsa_step": None,
            "spsa_sign": None,
            "example_index": int(index),
            "shots": shots,
        }
        for position, index in enumerate(indices)
    ]


def validate_scaling_layouts(
    backend: Any, protocol: Mapping[str, Any]
) -> list[dict[str, Any]]:
    from qiskit import transpile

    from src.infrastructure.qiskit_vqc_trainer import (
        _append_logical_measurements,
        _build_feature_map_and_ansatz,
    )

    if str(backend.name) != protocol["backend"]["name"]:
        raise PilotPreflightError("Scaling backend does not match the fixed protocol")
    if int(backend.num_qubits) < 20:
        raise PilotPreflightError("IBM Marrakesh does not expose 20 physical qubits")
    coupling = getattr(backend, "coupling_map", None)
    get_edges = getattr(coupling, "get_edges", None)
    if not callable(get_edges):
        raise PilotPreflightError("Backend coupling map is unavailable")
    edges = get_edges()
    report = []
    for model in protocol["models"]:
        n_qubits = int(model["logical_qubits"])
        layout = validate_connected_layout(
            model["physical_layout"],
            edges,
            logical_qubits=n_qubits,
            backend_qubits=int(backend.num_qubits),
        )
        circuit, _, _ = _build_feature_map_and_ansatz(
            n_qubits,
            n_features=int(model["input_dimension"]),
            feature_map_reps=int(protocol["architecture"]["feature_map_reps"]),
            ansatz_reps=int(protocol["architecture"]["ansatz_reps"]),
            entanglement=str(protocol["architecture"]["entanglement"]),
        )
        isa_circuit = transpile(
            circuit,
            backend=backend,
            initial_layout=list(layout),
            optimization_level=1,
            seed_transpiler=42,
        )
        measured = _append_logical_measurements(isa_circuit, n_qubits)
        measurement_count = sum(
            item.operation.name == "measure" for item in measured.data
        )
        if measurement_count != n_qubits or measured.num_clbits != n_qubits:
            raise PilotPreflightError(
                f"{model['model_id']} does not have one measurement per logical qubit"
            )
        report.append(
            {
                "model_id": str(model["model_id"]),
                "logical_qubits": n_qubits,
                "physical_layout": list(layout),
                "transpiled_depth": int(isa_circuit.depth()),
                "transpiled_operations": {
                    str(name): int(count)
                    for name, count in isa_circuit.count_ops().items()
                },
                "measurements": measurement_count,
            }
        )
    return report


def create_scaling_submission_authorization(
    protocol: Mapping[str, Any],
    *,
    submit_requested: bool,
    authorized_by: str,
    canary_job_id: str,
    resume_authorization_id: Optional[str] = None,
    fresh_run: bool = False,
) -> dict[str, Any]:
    if not submit_requested:
        raise PilotPreflightError("Scaling submission requires an explicit --submit")
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        raise PilotPreflightError("Scaling submission requires a declared authorizer")
    if protocol.get("experiment_id") != SCALING_EXPERIMENT_ID:
        raise PilotPreflightError("Unexpected scaling experiment identity")
    if protocol.get("submission_enabled") is not False:
        raise PilotPreflightError(
            "The scoped exception is valid only while the scaling gate remains disabled"
        )
    canary = protocol["canary"]
    if canary_job_id != canary["job_id"]:
        raise PilotPreflightError("Scaling submission requires the recorded Canary ID")

    resources = estimate_scaling_resources(protocol)
    if (
        resources["scaling_jobs"] != SCALING_MAX_JOBS
        or resources["scaling_pubs"] != SCALING_MAX_PUBS
        or resources["scaling_shots"] != SCALING_MAX_SHOTS
        or resources["total_jobs"] != SCALING_MAX_JOBS + 1
        or resources["total_pubs"] != SCALING_MAX_PUBS + 1
        or resources["total_shots"] != SCALING_MAX_SHOTS + 64
    ):
        raise PilotPreflightError(
            "Protocol resources differ from the explicit scaling authorization"
        )
    if (
        resources["scaling_jobs"] > int(protocol["resource_budget"]["internal_max_qpu_jobs"])
        or resources["scaling_shots"]
        > int(protocol["resource_budget"]["internal_max_total_qpu_shots"])
    ):
        raise PilotPreflightError("Scaling authorization would exceed internal limits")
    runs_path = SCALING_PROTOCOL_PATH.parent / "runs"
    if resume_authorization_id is None and not fresh_run and (
        SCALING_AUTHORIZATION_PATH.exists()
        or SCALING_RESUME_AUTHORIZATION_PATH.exists()
        or SCALING_JOB_RECORD_DIR.exists()
        or runs_path.exists()
    ):
        raise PilotPreflightError(
            "Scaling artifacts already exist; one-time authorization will not overwrite them"
        )
    if resume_authorization_id is not None and (
        not SCALING_AUTHORIZATION_PATH.is_file()
        or SCALING_JOB_RECORD_DIR.exists()
        or runs_path.exists()
    ):
        raise PilotPreflightError(
            "The existing scaling authorization cannot be resumed after job artifacts exist"
        )
    if resume_authorization_id is not None and fresh_run:
        raise PilotPreflightError("A resume cannot also create a fresh run")
    if fresh_run and SCALING_JOB_RECORD_DIR.exists():
        existing_store = DurableJobRecordStore(
            SCALING_JOB_RECORD_DIR,
            max_jobs=SCALING_MAX_JOBS,
            max_pubs=SCALING_MAX_PUBS,
            max_shots=SCALING_MAX_SHOTS,
            initial_history_status="usage_unknown",
        )
        existing_manifest = json.loads(
            existing_store.manifest_path.read_text(encoding="utf-8")
        )
        existing_records = existing_store._records_locked()
        if (
            existing_manifest.get("history_status") != "usage_unknown"
            or existing_records
        ):
            raise PilotPreflightError(
                "A fresh scaling run requires an unknown-history, empty scaling ledger"
            )

    if not (
        PILOT_JOB_RECORD_DIR.is_dir()
        and (PILOT_JOB_RECORD_DIR / "ledger_manifest.json").is_file()
        and (PILOT_JOB_RECORD_DIR / "events.jsonl").is_file()
    ):
        raise PilotPreflightError("The recorded Canary ledger is unavailable")
    pilot_protocol = load_protocol()
    global_store = DurableJobRecordStore(
        PILOT_JOB_RECORD_DIR,
        max_jobs=int(pilot_protocol["resource_budget"]["max_qpu_jobs"]),
        max_shots=int(pilot_protocol["resource_budget"]["max_total_qpu_shots"]),
    )
    global_store._verify_ledger()
    global_manifest = json.loads(
        global_store.manifest_path.read_text(encoding="utf-8")
    )
    if global_manifest.get("history_status") != "usage_unknown":
        raise PilotPreflightError(
            "The scoped authorization requires preserving history_status=usage_unknown"
        )
    canary_record = next(
        (
            record
            for record in global_store._records_locked()
            if record.get("job_id") == canary_job_id
        ),
        None,
    )
    q8_model = next(
        model for model in protocol["models"] if model["logical_qubits"] == 8
    )
    if (
        canary_record is None
        or canary_record.get("experiment_id") != PILOT_EXPERIMENT_ID
        or canary_record.get("phase") != "canary"
        or canary_record.get("status") != "completed"
        or canary_record.get("backend") != protocol["backend"]["name"]
        or canary_record.get("physical_layout") != q8_model["physical_layout"]
        or int(canary_record.get("pubs", 0)) != 1
        or int(canary_record.get("shots", 0)) != 64
    ):
        raise PilotPreflightError(
            "Completed Canary evidence does not match the authorized Q8 model"
        )

    if resume_authorization_id is not None:
        try:
            existing_authorization = json.loads(
                SCALING_AUTHORIZATION_PATH.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise PilotPreflightError(
                "The existing scaling authorization is invalid"
            ) from exc
        unsigned_authorization = {
            key: value
            for key, value in existing_authorization.items()
            if key != "authorization_sha256"
        }
        expected_authorization_hash = hashlib.sha256(
            json.dumps(
                unsigned_authorization,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        if (
            existing_authorization.get("authorization_sha256")
            != expected_authorization_hash
            or existing_authorization.get("authorization_id")
            != resume_authorization_id
            or existing_authorization.get("status") != "authorized_single_run"
            or existing_authorization.get("experiment_id") != SCALING_EXPERIMENT_ID
            or existing_authorization.get("protocol_sha256")
            != sha256_file(SCALING_PROTOCOL_PATH)
            or existing_authorization.get("authorized_by") != authorized_by.strip()
            or existing_authorization.get("canary_job_id") != canary_job_id
            or existing_authorization.get("canary_record_id")
            != canary_record["record_id"]
            or existing_authorization.get("run_id") is None
            or existing_authorization.get("backend") != protocol["backend"]["name"]
            or existing_authorization.get("instance") != protocol["backend"]["instance"]
            or existing_authorization.get("global_history_status") != "usage_unknown"
            or existing_authorization.get("global_history_status_modified") is not False
            or existing_authorization.get("submission_enabled_at_authorization")
            is not False
            or existing_authorization.get("scope")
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
                "The existing authorization does not match the requested resume"
            )
        if SCALING_RESUME_AUTHORIZATION_PATH.exists():
            try:
                resume_authorization = json.loads(
                    SCALING_RESUME_AUTHORIZATION_PATH.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise PilotPreflightError(
                    "The existing scaling resume authorization is invalid"
                ) from exc
            unsigned_resume = {
                key: value
                for key, value in resume_authorization.items()
                if key != "resume_authorization_sha256"
            }
            expected_resume_hash = hashlib.sha256(
                json.dumps(
                    unsigned_resume,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            if (
                resume_authorization.get("resume_authorization_sha256")
                != expected_resume_hash
                or resume_authorization.get("status") != "authorized_single_resume"
                or resume_authorization.get("parent_authorization_id")
                != existing_authorization.get("authorization_id")
                or resume_authorization.get("run_id")
                != existing_authorization.get("run_id")
                or resume_authorization.get("authorized_by") != authorized_by.strip()
                or resume_authorization.get("prior_job_records") != 0
                or resume_authorization.get("scope")
                != existing_authorization.get("scope")
            ):
                raise PilotPreflightError(
                    "The existing scaling resume authorization was already claimed"
                )
            resume_authorization["status"] = "resume_claimed"
            resume_authorization["claim_transition"] = (
                "explicit continuation after a local pre-connection check failure"
            )
            resume_authorization.pop("resume_authorization_sha256", None)
        else:
            resume_authorization = {
                "schema_version": 1,
                "resume_authorization_id": uuid.uuid4().hex,
                "parent_authorization_id": existing_authorization["authorization_id"],
                "run_id": existing_authorization["run_id"],
                "experiment_id": SCALING_EXPERIMENT_ID,
                "status": "resume_claimed",
                "authorized_by": authorized_by.strip(),
                "resumed_at": datetime.now(timezone.utc).isoformat(),
                "claim_transition": "explicitly authorized single continuation",
                "reason": "credential resolved after preflight stopped before connection",
                "prior_job_records": 0,
                "scope": existing_authorization["scope"],
            }
        resume_authorization["resume_authorization_sha256"] = hashlib.sha256(
            json.dumps(
                {
                    key: value
                    for key, value in resume_authorization.items()
                    if key != "resume_authorization_sha256"
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        if SCALING_RESUME_AUTHORIZATION_PATH.exists():
            with SCALING_RESUME_AUTHORIZATION_PATH.open(
                "r+", encoding="utf-8"
            ) as stream:
                stream.seek(0)
                json.dump(
                    resume_authorization,
                    stream,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                stream.write("\n")
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
        else:
            descriptor = os.open(
                SCALING_RESUME_AUTHORIZATION_PATH,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(
                    resume_authorization,
                    stream,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        return {
            **existing_authorization,
            "resume_authorization": resume_authorization,
        }

    authorization_id = uuid.uuid4().hex
    authorization_file = (
        f"submission_authorizations/{authorization_id}.json"
        if fresh_run
        else "submission_authorization.json"
    )
    authorization = {
        "schema_version": 1,
        "authorization_id": authorization_id,
        "run_id": f"qnim-scaling-{uuid.uuid4().hex[:16]}",
        "experiment_id": SCALING_EXPERIMENT_ID,
        "authorization_kind": "fresh" if fresh_run else "initial",
        "authorization_file": authorization_file,
        "status": "authorized_single_run",
        "authorized_by": authorized_by.strip(),
        "authorized_at": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256_file(SCALING_PROTOCOL_PATH),
        "backend": protocol["backend"]["name"],
        "instance": protocol["backend"]["instance"],
        "canary_job_id": canary_job_id,
        "canary_record_id": canary_record["record_id"],
        "global_history_status": "usage_unknown",
        "global_history_status_modified": False,
        "submission_enabled_at_authorization": False,
        "scope": {
            "max_new_jobs": SCALING_MAX_JOBS,
            "max_pubs": SCALING_MAX_PUBS,
            "max_shots": SCALING_MAX_SHOTS,
            "allowed_phases": ["scaling_training", "scaling_validation"],
            "test_access": False,
            "simulator": False,
            "automatic_retries": False,
        },
    }
    authorization["authorization_sha256"] = hashlib.sha256(
        json.dumps(
            authorization,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    if fresh_run:
        SCALING_AUTHORIZATION_DIR.mkdir(parents=True, exist_ok=True)
        authorization_path = SCALING_AUTHORIZATION_DIR / f"{authorization_id}.json"
    else:
        authorization_path = SCALING_AUTHORIZATION_PATH
    descriptor = os.open(
        authorization_path,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(authorization, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return authorization


def require_scaling_submission(
    protocol: Mapping[str, Any],
    *,
    submit_requested: bool,
    authorized_by: str,
    canary_job_id: str,
    authorization: Mapping[str, Any],
    resume_authorization_id: Optional[str] = None,
    fresh_run: bool = False,
) -> dict[str, int]:
    if not submit_requested:
        raise PilotPreflightError("Scaling submission requires an explicit --submit")
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        raise PilotPreflightError("Scaling submission requires a declared authorizer")
    if protocol.get("submission_enabled") is not False:
        raise PilotPreflightError(
            "Scoped scaling authorization requires submission_enabled=false"
        )
    transient_resume = authorization.get("resume_authorization")
    base_authorization = {
        key: value
        for key, value in authorization.items()
        if key != "resume_authorization"
    }
    authorization_file = base_authorization.get(
        "authorization_file", "submission_authorization.json"
    )
    relative_path = Path(str(authorization_file))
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
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or not authorization_path.is_absolute()
        or root not in authorization_path.parents
        or authorization_path.suffix != ".json"
        or not authorization_path.is_file()
    ):
        raise PilotPreflightError("Scaling authorization record path is invalid")
    saved_authorization = json.loads(
        authorization_path.read_text(encoding="utf-8")
    )
    if saved_authorization != base_authorization:
        raise PilotPreflightError("Scaling authorization record changed after creation")
    if (
        authorization.get("authorized_by") != authorized_by.strip()
        or authorization.get("canary_job_id") != canary_job_id
        or authorization.get("experiment_id") != SCALING_EXPERIMENT_ID
        or authorization.get("protocol_sha256") != sha256_file(SCALING_PROTOCOL_PATH)
        or authorization.get("status") != "authorized_single_run"
        or (authorization.get("authorization_kind") == "fresh") != fresh_run
    ):
        raise PilotPreflightError("Scoped scaling authorization does not match this run")
    matching_resume = None
    if SCALING_RESUME_AUTHORIZATION_PATH.is_file():
        matching_resume = json.loads(
            SCALING_RESUME_AUTHORIZATION_PATH.read_text(encoding="utf-8")
        )
        if matching_resume.get("parent_authorization_id") != saved_authorization.get(
            "authorization_id"
        ):
            matching_resume = None
    if resume_authorization_id is None:
        if transient_resume is not None or matching_resume is not None:
            raise PilotPreflightError(
                "A prior scaling authorization requires its explicit resume ID"
            )
    else:
        if (
            not isinstance(transient_resume, Mapping)
            or transient_resume.get("parent_authorization_id")
            != resume_authorization_id
            or matching_resume is None
        ):
            raise PilotPreflightError(
                "Scaling resume authorization is missing or changed"
            )
        saved_resume = matching_resume
        resume_hash = saved_resume.get("resume_authorization_sha256")
        unsigned_resume = {
            key: value
            for key, value in saved_resume.items()
            if key != "resume_authorization_sha256"
        }
        expected_resume_hash = hashlib.sha256(
            json.dumps(
                unsigned_resume,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        if (
            saved_resume != dict(transient_resume)
            or resume_hash != expected_resume_hash
            or saved_resume.get("status") != "resume_claimed"
            or saved_resume.get("parent_authorization_id")
            != saved_authorization.get("authorization_id")
            or saved_resume.get("run_id") != saved_authorization.get("run_id")
            or saved_resume.get("authorized_by") != authorized_by.strip()
            or saved_resume.get("prior_job_records") != 0
        ):
            raise PilotPreflightError(
                "Scaling resume authorization failed its integrity checks"
            )
    totals = estimate_scaling_resources(protocol)
    if (
        totals["scaling_jobs"] != SCALING_MAX_JOBS
        or totals["scaling_pubs"] != SCALING_MAX_PUBS
        or totals["scaling_shots"] != SCALING_MAX_SHOTS
    ):
        raise PilotPreflightError("Authorized scaling budget no longer matches protocol")
    return totals


@dataclass
class _PendingEvaluation:
    model_id: str
    sign: str
    context: dict[str, Any]
    pubs: Sequence[Any]
    job_slice: Any = None
    error: Optional[BaseException] = None
    done: bool = False


class _JobResultSlice:
    def __init__(self, job: Any, result: Sequence[Any]):
        self._job = job
        self._result = result

    def job_id(self) -> str:
        return self._job.job_id()

    def metrics(self) -> Any:
        return self._job.metrics()

    def result(self) -> Sequence[Any]:
        return self._result


class ScalingSamplerAdapter:
    """Thread-local model/sign adapter feeding one shared SPSA-step job."""

    def __init__(self, batcher: "ScalingStepBatcher", model_id: str, sign: str):
        self._batcher = batcher
        self._model_id = model_id
        self._sign = sign
        self._local = threading.local()

    def set_evaluation_context(self, context: Mapping[str, Any]) -> None:
        self._local.context = dict(context)

    def run(self, pubs: Sequence[Any], *, shots: int) -> Any:
        context = getattr(self._local, "context", None)
        if context is None:
            raise PilotPreflightError("SPSA PUBs have no model evaluation context")
        return self._batcher.submit(
            self._model_id, self._sign, context, pubs, shots
        )


class ScalingStepBatcher:
    """Submits the four independent models' plus/minus PUBs as one job per step."""

    def __init__(
        self,
        models: Sequence[Mapping[str, Any]],
        durable_sampler: DurableSampler,
        job_store: DurableJobRecordStore,
        *,
        batch_size: int,
        shots: int,
        wait_timeout_seconds: float = 120.0,
    ):
        self.models = list(models)
        self.model_ids = [str(model["model_id"]) for model in models]
        self.durable_sampler = durable_sampler
        self.job_store = job_store
        self.batch_size = batch_size
        self.shots = shots
        self.wait_timeout_seconds = wait_timeout_seconds
        self._condition = threading.Condition()
        self._step: Optional[int] = None
        self._pending: dict[tuple[str, str], _PendingEvaluation] = {}
        self._failed: Optional[BaseException] = None
        self._batching = False
        self._submitted = False
        self._record_path: Optional[Path] = None

    def adapter(self, model_id: str, sign: str) -> ScalingSamplerAdapter:
        if model_id not in self.model_ids or sign not in {"plus", "minus"}:
            raise ValueError("Unknown model or SPSA sign")
        return ScalingSamplerAdapter(self, model_id, sign)

    def begin_step(self, step: int) -> None:
        with self._condition:
            if self._pending or self._batching:
                raise PilotPreflightError("Previous SPSA step is not fully drained")
            self._step = step
            self._failed = None
            self._submitted = False
            self._record_path = None

    def abort_step(self, error: BaseException) -> None:
        with self._condition:
            if self._failed is None:
                self._failed = error
            for pending in self._pending.values():
                pending.error = self._failed
                pending.done = True
            self._condition.notify_all()

    def submit(
        self,
        model_id: str,
        sign: str,
        context: Mapping[str, Any],
        pubs: Sequence[Any],
        shots: int,
    ) -> _JobResultSlice:
        key = (model_id, sign)
        if len(pubs) != self.batch_size or shots != self.shots:
            raise PilotPreflightError("Grouped SPSA PUB count or shots are incorrect")
        if int(context.get("step", 0)) != self._step:
            raise PilotPreflightError("SPSA evaluation belongs to a different step")
        pending = _PendingEvaluation(model_id, sign, dict(context), list(pubs))
        leader = False
        with self._condition:
            if self._failed is not None:
                raise self._failed
            if key in self._pending:
                raise PilotPreflightError("Duplicate model/sign evaluation in SPSA step")
            self._pending[key] = pending
            self._condition.notify_all()
            deadline = time.monotonic() + self.wait_timeout_seconds
            while (
                len(self._pending) < len(self.model_ids) * 2
                and self._failed is None
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._failed = TimeoutError(
                        "Timed out waiting for all eight model/sign PUB batches"
                    )
                    self._condition.notify_all()
                    break
                self._condition.wait(remaining)
            if self._failed is not None:
                pending.error = self._failed
                pending.done = True
                raise self._failed
            if not self._submitted:
                self._batching = True
                self._submitted = True
                leader = True
            if not leader:
                while not pending.done:
                    self._condition.wait()
                if pending.error is not None:
                    raise pending.error
                return pending.job_slice

        if leader:
            self._submit_complete_step()
        with self._condition:
            while not pending.done:
                self._condition.wait()
            if pending.error is not None:
                raise pending.error
            return pending.job_slice

    def _submit_complete_step(self) -> None:
        try:
            ordered = [
                self._pending[(model_id, sign)]
                for model_id in self.model_ids
                for sign in ("plus", "minus")
            ]
            if len(ordered) != 8:
                raise PilotPreflightError("A shared SPSA job requires eight evaluations")
            pubs = [pub for evaluation in ordered for pub in evaluation.pubs]
            evaluation_contexts = {
                (evaluation.model_id, evaluation.sign): evaluation.context
                for evaluation in ordered
            }
            manifest = build_spsa_pub_manifest(
                self.models,
                evaluation_contexts,
                step=int(self._step),
                shots=self.shots,
                batch_size=self.batch_size,
            )
            parameter_digest = hashlib.sha256(
                json.dumps(
                    {
                        f"{model_id}:{sign}": context["parameters_sha256"]
                        for (model_id, sign), context in sorted(
                            evaluation_contexts.items()
                        )
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            self.durable_sampler.set_execution_context(
                {
                    "parameter_hash": parameter_digest,
                    "optimizer_state": {
                        "optimizer": "HardwareSPSAOptimizer",
                        "step": int(self._step),
                        "evaluation_role": "shared_spsa_plus_minus",
                        "models": [
                            {
                                "model_id": model["model_id"],
                                "logical_qubits": int(model["logical_qubits"]),
                                "physical_layout": list(model["physical_layout"]),
                                "plus_parameters_sha256": evaluation_contexts[
                                    (model["model_id"], "plus")
                                ]["parameters_sha256"],
                                "minus_parameters_sha256": evaluation_contexts[
                                    (model["model_id"], "minus")
                                ]["parameters_sha256"],
                            }
                            for model in self.models
                        ],
                    },
                    "sampling_policy": {
                        "split": "train",
                        "batch_size_per_model": self.batch_size,
                        "model_count": len(self.models),
                        "shots_per_circuit": self.shots,
                    },
                    "job_tags": [
                        SCALING_EXPERIMENT_ID,
                        "scaling-training",
                        f"spsa-step-{self._step}",
                    ],
                    "pub_manifest": manifest,
                }
            )
            job = self.durable_sampler.run(pubs, shots=self.shots)
            results = list(job.result())
            if len(results) != len(pubs):
                raise RuntimeError(
                    "Shared Runtime result count differs from submitted PUB count"
                )
            record_path = self.durable_sampler.last_record_path
            if record_path is None:
                raise PilotPreflightError("Shared SPSA job has no durable record")
            start = 0
            with self._condition:
                for evaluation in ordered:
                    stop = start + len(evaluation.pubs)
                    evaluation.job_slice = _JobResultSlice(
                        job, results[start:stop]
                    )
                    evaluation.done = True
                    start = stop
                self._record_path = record_path
                self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._failed = exc
                for evaluation in self._pending.values():
                    evaluation.error = exc
                    evaluation.done = True
                self._condition.notify_all()
            raise
        finally:
            with self._condition:
                self._batching = False
                self._condition.notify_all()

    def finalize_step(self, updates: Optional[Mapping[str, Any]] = None) -> None:
        with self._condition:
            if self._failed is not None:
                raise PilotPreflightError(
                    "Cannot finalize an SPSA step after a grouped evaluation failed"
                ) from self._failed
            if len(self._pending) != len(self.model_ids) * 2 or any(
                not item.done for item in self._pending.values()
            ):
                raise PilotPreflightError("Cannot finalize an incomplete SPSA batch")
            record_path = self._record_path
            self._pending = {}
            self._step = None
        if record_path is None:
            raise PilotPreflightError("Shared SPSA result has no durable record")
        self.job_store.finalize_success(record_path, dict(updates or {}))
