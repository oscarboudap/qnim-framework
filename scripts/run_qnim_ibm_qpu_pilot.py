"""Preflight and explicitly gated runner for QNIM_IBM_QPU_PILOT_V1."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PILOT_IBM_INSTANCE = (
    "crn:v1:bluemix:public:quantum-computing:us-east:"
    "a/977b7f2761524fe8a66798f7b0124787:"
    "5da461ab-39fe-40fd-bcbd-26a5029f840f::"
)
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.infrastructure.qnim_ibm_qpu_pilot import (
    CANARY_MAX_JOBS,
    CANARY_MAX_PUBS,
    CANARY_MAX_SHOTS,
    PILOT_EXPERIMENT_ID,
    PILOT_JOB_RECORD_DIR,
    PILOT_PROTOCOL_PATH,
    PILOT_TRANSPILER_CONFIGURATION,
    DurableJobRecordStore,
    PilotPreflightError,
    _hash_pub_circuits,
    estimate_resources,
    find_connected_linear_layouts,
    load_protocol,
    load_train_validation_splits,
    local_preflight,
    parameter_sha256,
    query_ibm_preflight,
    require_submission_enabled,
    safe_instance_metadata,
    save_parameter_checkpoint,
    sha256_file,
    validate_connected_layout,
    verify_parameter_checkpoint,
    verify_dataset_provenance,
    write_json_metadata,
)


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _parse_layout(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Layout must be comma-separated physical-qubit indices"
        ) from exc


def _require_legacy_hardware_disabled() -> None:
    if os.environ.get("USE_REAL_HARDWARE", "False").lower() == "true":
        raise PilotPreflightError(
            "USE_REAL_HARDWARE must be disabled for the isolated q8 pilot"
        )


def _repository_dataset_path(protocol: dict[str, Any]) -> Path:
    return REPOSITORY_ROOT / protocol["dataset"]["relative_path"]


def _preflight_report(protocol: dict[str, Any]) -> dict[str, Any]:
    report = local_preflight(protocol)
    report["protocol_path"] = str(PILOT_PROTOCOL_PATH.relative_to(REPOSITORY_ROOT))
    report["protocol_sha256"] = sha256_file(PILOT_PROTOCOL_PATH)
    report["submission_enabled"] = protocol["submission_enabled"]
    return report


def _backend_calibration_metadata(backend: Any) -> dict[str, Any]:
    status_obj = backend.status()
    report: dict[str, Any] = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "backend_name": str(backend.name),
        "backend_version": getattr(backend, "backend_version", None),
        "operational": getattr(status_obj, "operational", None),
        "pending_jobs": getattr(status_obj, "pending_jobs", None),
        "status_message": getattr(status_obj, "status_msg", None),
    }
    properties = backend.properties()
    if properties is None:
        raise PilotPreflightError("Backend calibration properties are unavailable")
    report["last_update_date"] = str(properties.last_update_date)
    report["qubits"] = [
        [
            {
                "name": item.name,
                "value": item.value,
                "unit": item.unit,
                "date": str(item.date),
            }
            for item in qubit
        ]
        for qubit in properties.qubits
    ]
    report["gates"] = [
        {
            "name": gate.gate,
            "qubits": list(gate.qubits),
            "parameters": [
                {
                    "name": item.name,
                    "value": item.value,
                    "unit": item.unit,
                    "date": str(item.date),
                }
                for item in gate.parameters
            ],
        }
        for gate in properties.gates
    ]
    return report


def _build_canary_source(protocol: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
    from src.infrastructure.qiskit_vqc_trainer import (
        _bind_sample,
        _build_feature_map_and_ansatz,
    )

    protocol = protocol or load_protocol()
    logical_qubits = int(protocol["model"]["logical_qubits"])
    if logical_qubits != 8 or int(protocol["model"]["input_dimension"]) != 8:
        raise PilotPreflightError("Canary is frozen to eight logical/PCA features")

    combined, x_params, ansatz_params = _build_feature_map_and_ansatz(
        logical_qubits,
        n_features=8,
        feature_map_reps=int(protocol["model"]["feature_map_reps"]),
        ansatz_reps=int(protocol["model"]["ansatz_reps"]),
        entanglement=str(protocol["model"]["entanglement"]),
    )
    synthetic_input = np.linspace(-0.2, 0.2, 8, dtype=np.float64)
    ansatz_parameters = np.zeros(len(ansatz_params), dtype=np.float64)
    bound = _bind_sample(
        combined, x_params, ansatz_params, synthetic_input, ansatz_parameters
    )
    return bound, {
        "synthetic_input": synthetic_input.tolist(),
        "input_sha256": parameter_sha256(synthetic_input),
        "ansatz_parameters": ansatz_parameters.tolist(),
        "ansatz_parameters_sha256": parameter_sha256(ansatz_parameters),
        "logical_qubits": logical_qubits,
        "pca_components": 8,
        "classes": int(protocol["model"]["classes"]),
    }


def _build_canary_circuit(
    backend: Any,
    physical_layout: tuple[int, ...],
    *,
    source_circuit: Any | None = None,
    source_metadata: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    from qiskit import transpile

    from src.infrastructure.qiskit_vqc_trainer import _append_logical_measurements

    protocol = load_protocol()
    if tuple(physical_layout) != (3, 4, 5, 6, 7, 8, 9, 10):
        raise PilotPreflightError("Canary requires the frozen Marrakesh layout")
    if str(backend.name) != "ibm_marrakesh":
        raise PilotPreflightError("Canary requires backend ibm_marrakesh")
    if source_circuit is None:
        source_circuit, source_metadata = _build_canary_source()
    if source_metadata is None:
        raise PilotPreflightError("Canary source metadata is missing")
    compiled = transpile(
        source_circuit,
        backend=backend,
        initial_layout=list(physical_layout),
        **PILOT_TRANSPILER_CONFIGURATION,
    )
    if compiled.parameters:
        raise PilotPreflightError("Canary transpilation left unbound parameters")
    logical_qubits = 8
    measured = _append_logical_measurements(compiled, logical_qubits)
    if measured.num_qubits != int(backend.num_qubits):
        raise PilotPreflightError(
            "Canary transpilation did not preserve the complete backend wire set"
        )
    if (
        measured.num_clbits != logical_qubits
        or len(measured.cregs) != 1
        or measured.cregs[0].name != "meas"
        or sum(item.operation.name == "measure" for item in measured.data)
        != logical_qubits
    ):
        raise PilotPreflightError("Canary circuit must measure only meas[0..7]")

    final_layout = list(
        measured.layout.final_index_layout(filter_ancillas=True)
    )
    return measured, {
        **source_metadata,
        "logical_to_physical": final_layout,
        "transpiler_configuration": {
            **PILOT_TRANSPILER_CONFIGURATION,
            "initial_layout": list(physical_layout),
        },
        "logical_qubits": logical_qubits,
        "pca_components": 8,
        "classes": int(protocol["model"]["classes"]),
    }


def _execute_canary(
    protocol: dict[str, Any],
    *,
    backend_name: str,
    physical_layout: tuple[int, ...],
    authorized_by: str,
    authorization_declared: bool,
    usage_unknown_exception_authorized: bool = False,
) -> dict[str, Any]:
    _require_legacy_hardware_disabled()
    if authorization_declared is not True:
        raise PilotPreflightError("Canary authorization was not explicitly declared")
    if usage_unknown_exception_authorized:
        if protocol.get("submission_enabled") is not False:
            raise PilotPreflightError(
                "The exceptional Canary requires submission_enabled=false"
            )
    else:
        require_submission_enabled(protocol, submit_requested=True)
    if backend_name != "ibm_marrakesh":
        raise PilotPreflightError("Canary backend is frozen to ibm_marrakesh")
    if tuple(physical_layout) != (3, 4, 5, 6, 7, 8, 9, 10):
        raise PilotPreflightError("Canary physical layout is frozen")
    if not authorized_by.strip():
        raise PilotPreflightError("Canary requires a named explicit authorization")

    from src.ibm_credentials import get_ibm_quantum_token

    token = get_ibm_quantum_token()
    if not token:
        raise PilotPreflightError(
            "IBM_QUANTUM_TOKEN is unavailable; no login was attempted"
        )

    store = DurableJobRecordStore(
        PILOT_JOB_RECORD_DIR,
        max_jobs=int(protocol["resource_budget"]["max_qpu_jobs"]),
        max_shots=int(protocol["resource_budget"]["max_total_qpu_shots"]),
        history_provenance={
            "scope": PILOT_EXPERIMENT_ID,
            "account_history_consulted": False,
            "basis": "repository inventory only",
        },
    )

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from src.infrastructure.qiskit_vqc_trainer import _extract_runtime_counts
    from src.infrastructure.qnim_ibm_qpu_pilot import DurableSampler

    source_circuit, source_metadata = _build_canary_source(protocol)
    source_circuit_sha256 = _hash_pub_circuits([(source_circuit, [])])
    run_id = f"qnim-ibm-canary-{uuid.uuid4().hex[:12]}"
    job_tags = [
        "qnim",
        "qnim-canary",
        "qnim-ibm-qpu-pilot-v1",
        run_id,
    ]
    record_metadata = {
        "run_id": run_id,
        "experiment_id": PILOT_EXPERIMENT_ID,
        "phase": "canary",
        "protocol_hash": sha256_file(PILOT_PROTOCOL_PATH),
        "dataset_hashes": {},
        "dataset_provenance": {
            "dataset_accessed": False,
            "source": "deterministic synthetic input",
        },
        "pca_hash": None,
        "source_circuit_sha256": source_circuit_sha256,
        "parameter_hash": source_metadata["ansatz_parameters_sha256"],
        "logical_qubits": 8,
        "backend": backend_name,
        "instance": None,
        "physical_layout": list(physical_layout),
        "transpiler_configuration": {
            **PILOT_TRANSPILER_CONFIGURATION,
            "initial_layout": list(physical_layout),
        },
        "optimizer_state": {
            "optimizer": "none",
            "phase": "independent_canary",
            "weights_updated": False,
        },
        "random_seed": int(protocol["hardware_spsa"]["seed"]),
        "sampling_policy": {
            "role": "canary",
            "shots_per_circuit": CANARY_MAX_SHOTS,
            "pubs": CANARY_MAX_PUBS,
        },
        "calibration_metadata": {},
        "authorization": {
            "phase": "canary",
            "authorized_by": authorized_by.strip(),
            "authorized_at": datetime.now(timezone.utc).isoformat(),
        },
        "job_tags": job_tags,
        **source_metadata,
    }
    intent_path = None
    exception_authorization_id = None
    if usage_unknown_exception_authorized:
        record_metadata["submission_authorization_run_id"] = run_id
        exception_authorization_id, intent_path = (
            store.authorize_exceptional_canary_intent(
                f"{run_id}-job-0001",
                record_metadata,
                pubs=CANARY_MAX_PUBS,
                shots_per_pub=CANARY_MAX_SHOTS,
                circuit_sha256=source_circuit_sha256,
                authorized_by=authorized_by,
            )
        )
        record_metadata["exceptional_canary_authorization_id"] = (
            exception_authorization_id
        )
    else:
        store.require_usage_verified()
        store.check_budget(
            CANARY_MAX_JOBS,
            CANARY_MAX_SHOTS,
            additional_pubs=CANARY_MAX_PUBS,
            phase="canary",
        )

    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=token,
        instance=PILOT_IBM_INSTANCE,
    )
    backend = service.backend(backend_name)
    coupling = getattr(backend, "coupling_map", None)
    get_edges = getattr(coupling, "get_edges", None)
    if not callable(get_edges):
        raise PilotPreflightError("Selected backend does not expose a coupling map")
    layout = validate_connected_layout(
        physical_layout,
        get_edges(),
        logical_qubits=8,
        backend_qubits=int(backend.num_qubits),
    )
    calibration = _backend_calibration_metadata(backend)
    if calibration.get("operational") is not True:
        raise PilotPreflightError("Selected IBM backend is not currently operational")
    measured, circuit_metadata = _build_canary_circuit(
        backend,
        layout,
        source_circuit=source_circuit,
        source_metadata=source_metadata,
    )
    pubs = [(measured, [])]
    if len(pubs) != CANARY_MAX_PUBS or CANARY_MAX_SHOTS != 64:
        raise PilotPreflightError("Canary must contain exactly one PUB and 64 shots")
    submitted_circuit_sha256 = _hash_pub_circuits(pubs)
    account_scope = safe_instance_metadata(service)
    record_metadata["instance"] = PILOT_IBM_INSTANCE
    sampler = DurableSampler(
        SamplerV2(mode=backend),
        store,
        record_metadata,
        exceptional_canary_authorization_id=exception_authorization_id,
        precreated_intent_path=intent_path,
    )
    sampler.set_execution_context(
        {
            "parameter_hash": circuit_metadata["ansatz_parameters_sha256"],
            "optimizer_state": record_metadata["optimizer_state"],
            "sampling_policy": record_metadata["sampling_policy"],
        }
    )
    job = sampler.run(pubs, shots=CANARY_MAX_SHOTS)
    job_id = job.job_id()
    runtime_tags = None
    if usage_unknown_exception_authorized:
        runtime_tags = job.update_tags(job_tags)
    runtime_result = job.result()
    runtime_status = str(job.status()).lower().split(".")[-1]
    if runtime_status not in {"done", "completed"}:
        raise RuntimeError(
            f"Canary returned a non-success terminal Runtime status: {runtime_status}"
        )
    if len(runtime_result) != CANARY_MAX_PUBS:
        raise RuntimeError("Canary Runtime returned a non-singleton PUB result")
    result_data = runtime_result[0].data
    counts = _extract_runtime_counts(
        runtime_result[0], CANARY_MAX_SHOTS, 8, 0
    )
    canary_validation = {
        "valid": True,
        "register_names": list(result_data.keys()),
        "num_bits": int(result_data.meas.num_bits),
        "num_shots": int(result_data.meas.num_shots),
        "counts_total": sum(counts.values()),
        "counts": counts,
        "runtime_status": runtime_status,
        "logical_to_physical": circuit_metadata["logical_to_physical"],
        "backend_calibration": calibration,
        "instance": PILOT_IBM_INSTANCE,
        "submitted_circuit_sha256": submitted_circuit_sha256,
    }
    if runtime_tags is not None:
        canary_validation["runtime_tags"] = runtime_tags
    sampler.update_last_record(
        {
            "canary_validation": canary_validation,
            "runtime_status": runtime_status,
            "weights_updated": False,
        }
    )
    if sampler.last_record_path is None:
        raise PilotPreflightError("Canary record path was not persisted")
    record = json.loads(sampler.last_record_path.read_text(encoding="utf-8"))
    return {
        "phase": "canary",
        "run_id": run_id,
        "job_id": job_id,
        "backend": backend_name,
        "physical_layout": list(layout),
        "circuit_sha256": record["circuit_sha256"],
        "submitted_circuit_sha256": record.get("submitted_circuit_sha256"),
        "result_sha256": record["result_sha256"],
        "shots": CANARY_MAX_SHOTS,
        "pubs": CANARY_MAX_PUBS,
        "canary_validation": canary_validation,
        "status": record["status"],
        "qpu_seconds": record.get("qpu_seconds"),
        "resource_units": record.get("resource_units"),
        "metrics_unavailable_type": record.get("metrics_unavailable_type"),
        "runtime_tags": runtime_tags,
        "record_path": str(sampler.last_record_path),
        "weights_updated": False,
    }


def _execute_pilot(
    protocol: dict[str, Any],
    *,
    backend_name: str,
    physical_layout: tuple[int, ...],
    canary_job_id: str,
    authorized_by: str,
    authorization_declared: bool,
) -> dict[str, Any]:
    _require_legacy_hardware_disabled()
    if authorization_declared is not True:
        raise PilotPreflightError("Pilot authorization was not explicitly declared")
    require_submission_enabled(protocol, submit_requested=True)
    if backend_name != "ibm_marrakesh":
        raise PilotPreflightError("Pilot backend is frozen to ibm_marrakesh")
    if tuple(physical_layout) != (3, 4, 5, 6, 7, 8, 9, 10):
        raise PilotPreflightError("Pilot physical layout is frozen")
    if not authorized_by.strip():
        raise PilotPreflightError("Pilot requires a named second authorization")
    preflight = local_preflight(protocol)
    if preflight["installed_versions"]["qiskit"] != protocol["software"]["qiskit"]:
        raise PilotPreflightError("Installed Qiskit does not match the protocol pin")
    if (
        preflight["installed_versions"]["qiskit-ibm-runtime"]
        != protocol["software"]["qiskit-ibm-runtime"]
    ):
        raise PilotPreflightError("Installed IBM Runtime does not match the protocol pin")

    resources = estimate_resources(protocol)
    for key in (
        "local_qnspsa_objective_calls",
        "local_sampler_runs",
        "local_pubs_and_circuits",
        "local_shots",
        "local_reference_evaluations",
        "local_readout_warm_start_and_refit_runs",
    ):
        resources[key] = 0
    run_id = f"qnim-ibm-pilot-{uuid.uuid4().hex[:12]}"
    store = DurableJobRecordStore(
        PILOT_JOB_RECORD_DIR,
        max_jobs=int(protocol["resource_budget"]["max_qpu_jobs"]),
        max_shots=int(protocol["resource_budget"]["max_total_qpu_shots"]),
        history_provenance={
            "scope": PILOT_EXPERIMENT_ID,
            "account_history_consulted": False,
            "basis": "repository inventory only",
        },
    )
    store.require_usage_verified()
    canary_acceptance = store.require_accepted_canary(canary_job_id)
    store.check_budget(
        resources["total_qpu_jobs"],
        resources["total_qpu_shots"],
        additional_pubs=resources["total_qpu_pubs_and_circuits"],
    )

    from src.ibm_credentials import get_ibm_quantum_token
    from qiskit_ibm_runtime import QiskitRuntimeService
    from src.infrastructure.qiskit_vqc_trainer import QiskitVQCTrainer

    token = get_ibm_quantum_token()
    if not token:
        raise PilotPreflightError("IBM_QUANTUM_TOKEN is unavailable; no login was attempted")
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=token,
        instance=PILOT_IBM_INSTANCE,
    )
    backend = service.backend(backend_name)
    account_scope = safe_instance_metadata(service)
    if int(backend.num_qubits) < int(protocol["model"]["logical_qubits"]):
        raise PilotPreflightError("Selected backend has fewer than eight qubits")
    coupling = getattr(backend, "coupling_map", None)
    get_edges = getattr(coupling, "get_edges", None)
    if not callable(get_edges):
        raise PilotPreflightError("Selected backend does not expose a coupling map")
    layout = validate_connected_layout(
        physical_layout,
        get_edges(),
        logical_qubits=int(protocol["model"]["logical_qubits"]),
        backend_qubits=int(backend.num_qubits),
    )
    calibration = _backend_calibration_metadata(backend)
    dataset_dir = _repository_dataset_path(protocol)
    splits, provenance = load_train_validation_splits(
        dataset_dir, protocol, REPOSITORY_ROOT
    )
    run_dir = (
        REPOSITORY_ROOT
        / "results"
        / "scaling_study"
        / "qnim_ibm_qpu_pilot_v1"
        / "runs"
        / run_id
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    protocol_hash = sha256_file(PILOT_PROTOCOL_PATH)
    run_metadata = {
        "experiment_id": protocol["experiment_id"],
        "run_id": run_id,
        "protocol_sha256": protocol_hash,
        "dataset_provenance": provenance,
        "algorithm_identity": {
            "pretraining": "seeded random initialization; no local sampler",
            "hardware_update": protocol["algorithm_identity"]["hardware_update"],
        },
        "model": protocol["model"],
        "initialization": {
            "method": "seeded random ansatz/readout parameters",
            "seed": int(protocol["local_pretraining"]["seed"]),
            "local_pretraining_executed": False,
        },
        "hardware_spsa": protocol["hardware_spsa"],
        "validation": protocol["validation"],
        "resource_estimate": resources,
        "backend": backend_name,
        "instance": PILOT_IBM_INSTANCE,
        "region": account_scope["region"],
        "physical_layout": list(layout),
        "calibration_metadata": calibration,
        "transpiler_configuration": {
            **PILOT_TRANSPILER_CONFIGURATION,
            "initial_layout": list(layout),
        },
        "canary_job_id": canary_job_id,
        "canary_acceptance": canary_acceptance,
        "pilot_authorization": {
            "authorized_by": authorized_by.strip(),
            "authorized_at": datetime.now(timezone.utc).isoformat(),
        },
        "test_accessed": False,
    }
    write_json_metadata(run_dir / "run_manifest.json", run_metadata)
    trainer = QiskitVQCTrainer(
        mode="ibm",
        token=token,
        backend_name=backend_name,
        training_batch_size=int(protocol["local_pretraining"]["batch_size"]),
        hardware_shots=int(protocol["hardware_spsa"]["shots"]),
        hardware_batch_size=int(protocol["hardware_spsa"]["batch_size"]),
        hardware_finetune_steps=int(protocol["hardware_spsa"]["steps"]),
        n_hw_validation=int(protocol["validation"]["examples"]),
        shots_validation=int(protocol["validation"]["shots"]),
        random_seed=int(protocol["local_pretraining"]["seed"]),
        feature_map_reps=int(protocol["model"]["feature_map_reps"]),
        ansatz_reps=int(protocol["model"]["ansatz_reps"]),
        entanglement=str(protocol["model"]["entanglement"]),
        learning_rate=float(protocol["hardware_spsa"]["learning_rate"]),
        reference_shots=int(protocol["hardware_spsa"]["reference_shots"]),
        readout_refit_every=int(protocol["local_pretraining"]["readout_refit_every"]),
        readout_hidden_size=int(protocol["model"]["readout_hidden_size"]),
        readout_mode=str(protocol["model"]["readout_mode"]),
        ibm_instance=PILOT_IBM_INSTANCE,
    )
    weights = trainer.initialize_hardware_parameters(
        n_qubits=int(protocol["model"]["logical_qubits"]),
        n_features=int(protocol["model"]["input_dimension"]),
        n_classes=int(protocol["model"]["classes"]),
        seed=int(protocol["local_pretraining"]["seed"]),
    )
    checkpoint_metadata = {
        "experiment_id": protocol["experiment_id"],
        "protocol_sha256": protocol_hash,
        "dataset_id": protocol["dataset"]["dataset_id"],
        "dataset_hashes": provenance["file_sha256"],
        "dataset_provenance": provenance,
        "pca_hash": provenance["pca_sha256"],
        "logical_qubits": int(protocol["model"]["logical_qubits"]),
        "transpiler_configuration": {
            **PILOT_TRANSPILER_CONFIGURATION,
            "initial_layout": list(layout),
        },
        "canary_job_id": canary_job_id,
        "optimizer": "seeded_random_initialization_without_sampler",
        "random_seed": int(protocol["local_pretraining"]["seed"]),
    }
    save_parameter_checkpoint(
        run_dir, "hardware_initialization", weights, checkpoint_metadata
    )

    job_record_metadata = {
        "run_id": run_id,
        "experiment_id": protocol["experiment_id"],
        "protocol_hash": protocol_hash,
        "dataset_hashes": provenance["file_sha256"],
        "dataset_provenance": provenance,
        "pca_hash": provenance["pca_sha256"],
        "parameter_hash": parameter_sha256(weights),
        "logical_qubits": int(protocol["model"]["logical_qubits"]),
        "backend": backend_name,
        "instance": PILOT_IBM_INSTANCE,
        "region": account_scope["region"],
        "physical_layout": list(layout),
        "transpiler_configuration": {
            **PILOT_TRANSPILER_CONFIGURATION,
            "initial_layout": list(layout),
        },
        "phase": "pilot",
        "canary_job_id": canary_job_id,
        "authorization": {
            "phase": "pilot",
            "authorized_by": authorized_by.strip(),
            "authorized_at": datetime.now(timezone.utc).isoformat(),
        },
        "optimizer_state": {
            "optimizer": "HardwareSPSAOptimizer",
            "steps_completed": 0,
        },
        "random_seed": int(protocol["hardware_spsa"]["seed"]),
        "sampling_policy": {
            "batch_size": int(protocol["hardware_spsa"]["batch_size"]),
            "shots": int(protocol["hardware_spsa"]["shots"]),
            "reference_every": int(protocol["hardware_spsa"]["reference_every"]),
        },
        "calibration_metadata": calibration,
    }
    adapted = trainer.fine_tune_on_hardware(
        initial_weights=weights,
        X_train=splits.X_train,
        y_train=splits.y_train,
        n_qubits=int(protocol["model"]["logical_qubits"]),
        n_features=int(protocol["model"]["input_dimension"]),
        steps=int(protocol["hardware_spsa"]["steps"]),
        batch_size=int(protocol["hardware_spsa"]["batch_size"]),
        shots=int(protocol["hardware_spsa"]["shots"]),
        reference_every=int(protocol["hardware_spsa"]["reference_every"]),
        seed=int(protocol["hardware_spsa"]["seed"]),
        physical_layout=layout,
        job_record_store=store,
        job_record_metadata=job_record_metadata,
    )
    save_parameter_checkpoint(
        run_dir,
        "hardware_spsa",
        adapted.parameters,
        {
            **checkpoint_metadata,
            "optimizer": protocol["algorithm_identity"]["hardware_update"],
            "job_ids": adapted.job_ids,
            "steps_completed": adapted.steps_completed,
        },
    )
    validation_metadata = {
        **job_record_metadata,
        "run_id": f"{run_id}-validation",
        "parameter_hash": parameter_sha256(adapted.parameters),
        "optimizer_state": {
            "optimizer": protocol["algorithm_identity"]["hardware_update"],
            "steps_completed": adapted.steps_completed,
        },
    }
    validation_result = trainer._validate_on_ibm(
        adapted.parameters,
        splits,
        int(protocol["model"]["logical_qubits"]),
        int(protocol["model"]["input_dimension"]),
        use_zne=bool(protocol["validation"]["use_zne"]),
        physical_layout=layout,
        job_record_store=store,
        job_record_metadata=validation_metadata,
    )
    validation_artifact = {
        **trainer.last_ibm_validation,
        "bootstrap_methodology": {
            "replicates": 10_000,
            "seed": 314_159,
            "seed_independent_of_validation_selection": True,
            "approval_status": "pending scientific review",
        },
    }
    write_json_metadata(run_dir / "validation_metrics.json", validation_artifact)
    verify_parameter_checkpoint(run_dir, "hardware_initialization")
    verify_parameter_checkpoint(run_dir, "hardware_spsa")
    return {
        "run_id": run_id,
        "algorithm_identity": run_metadata["algorithm_identity"],
        "backend": backend_name,
        "instance": PILOT_IBM_INSTANCE,
        "physical_layout": list(layout),
        "canary_job_id": canary_job_id,
        "transpiler_configuration": run_metadata["transpiler_configuration"],
        "resources_estimated": resources,
        "initialization": {
            "method": "seeded random ansatz/readout parameters",
            "local_pretraining_executed": False,
            "weights_sha256": parameter_sha256(weights),
        },
        "hardware_spsa": {
            "steps_completed": adapted.steps_completed,
            "jobs": adapted.jobs,
            "pubs": adapted.pubs,
            "shots": adapted.shots,
            "job_ids": adapted.job_ids,
        },
        "validation": {
            "split": "validation",
            "balanced_accuracy": validation_result[0],
            "balanced_accuracy_zne": validation_result[1],
            "n_examples": int(protocol["validation"]["examples"]),
            "metrics_artifact": "validation_metrics.json",
            "metrics_sha256": sha256_file(run_dir / "validation_metrics.json"),
        },
        "test_accessed": False,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Local package and protocol check; no account access")
    parser.add_argument("--query-ibm", action="store_true", help="Explicitly authenticate and query visible backend metadata; submits no job")
    parser.add_argument("--verify-dataset", action="store_true", help="Verify manifest/source/input hashes without loading arrays")
    parser.add_argument("--estimate", action="store_true", help="Print source-derived local and QPU resource estimates")
    parser.add_argument("--initialize-ledger", action="store_true", help="Create the append-only pilot ledger as usage_unknown; does not authorize submission")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--execute-canary", action="store_true", help="Request exactly one separately authorized 64-shot synthetic canary")
    actions.add_argument("--accept-canary-job-id", help="Persist human acceptance for a completed canary; no submission")
    actions.add_argument("--execute-pilot", action="store_true", help="Run local pretraining, hardware SPSA, then validation-only evaluation")
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Explicit submission authorization; ordinary submissions also require submission_enabled",
    )
    parser.add_argument("--authorize-canary", action="store_true", help="Separate canary authorization; disabled unless explicitly supplied")
    parser.add_argument(
        "--authorize-usage-unknown-canary",
        action="store_true",
        help="One-shot authorization for the fixed 8-qubit/64-shot Canary while history is usage_unknown",
    )
    parser.add_argument("--authorized-by", help="Human authorizing the single canary job")
    parser.add_argument("--authorize-pilot", action="store_true", help="Separate pilot authorization; disabled unless explicitly supplied")
    parser.add_argument("--pilot-authorized-by", help="Human authorizing the complete pilot")
    parser.add_argument("--canary-job-id", help="Previously accepted canary job ID required for pilot")
    parser.add_argument("--accepted-by", help="Human reviewer accepting a completed canary")
    parser.add_argument("--backend", help="Backend name returned by the explicit IBM preflight")
    parser.add_argument("--layout", type=_parse_layout, help="Ordered connected layout, e.g. 0,1,2,3,4,5,6,7")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    action_selected = any(
        (
            args.initialize_ledger,
            args.execute_canary,
            args.accept_canary_job_id is not None,
            args.execute_pilot,
        )
    )
    if args.submit and not (args.execute_canary or args.execute_pilot):
        raise PilotPreflightError("--submit is only valid with an execution phase")
    if args.authorize_canary and not args.execute_canary:
        raise PilotPreflightError("--authorize-canary requires --execute-canary")
    if args.authorize_usage_unknown_canary and not args.execute_canary:
        raise PilotPreflightError(
            "--authorize-usage-unknown-canary requires --execute-canary"
        )
    if args.authorize_pilot and not args.execute_pilot:
        raise PilotPreflightError("--authorize-pilot requires --execute-pilot")
    if args.execute_canary:
        if not (args.submit and args.authorize_canary and args.authorized_by):
            raise PilotPreflightError(
                "Canary requires --submit, --authorize-canary, and --authorized-by"
            )
        if args.verify_dataset:
            raise PilotPreflightError("Canary must not access or verify dataset files")
    if args.execute_pilot and not (
        args.submit
        and args.authorize_pilot
        and args.pilot_authorized_by
        and args.canary_job_id
    ):
        raise PilotPreflightError(
            "Pilot requires --submit, --authorize-pilot, --pilot-authorized-by, "
            "and --canary-job-id"
        )
    if args.accept_canary_job_id and (
        not args.accepted_by or args.submit or args.authorize_canary or args.authorize_pilot
    ):
        raise PilotPreflightError(
            "Canary acceptance requires --accepted-by and cannot authorize submission"
        )
    if args.initialize_ledger and action_selected:
        if args.execute_canary or args.accept_canary_job_id or args.execute_pilot:
            raise PilotPreflightError("Ledger initialization is a separate operation")
    if args.authorized_by and not args.execute_canary:
        raise PilotPreflightError("--authorized-by is only valid for a canary")
    if args.pilot_authorized_by and not args.execute_pilot:
        raise PilotPreflightError("--pilot-authorized-by is only valid for a pilot")
    if args.canary_job_id and not args.execute_pilot:
        raise PilotPreflightError("--canary-job-id is only valid for a pilot")
    if args.accepted_by and not args.accept_canary_job_id:
        raise PilotPreflightError("--accepted-by requires --accept-canary-job-id")

    protocol = load_protocol()
    reports = []
    if args.preflight:
        reports.append({"local_preflight": _preflight_report(protocol)})
    if args.query_ibm:
        from src.ibm_credentials import get_ibm_quantum_token

        reports.append({"ibm_preflight": query_ibm_preflight(get_ibm_quantum_token())})
    if args.verify_dataset:
        reports.append(
            {
                "dataset_provenance": verify_dataset_provenance(
                    _repository_dataset_path(protocol),
                    protocol,
                    REPOSITORY_ROOT,
                )
            }
        )
    if args.estimate:
        reports.append({"resource_estimate": estimate_resources(protocol)})
    if args.initialize_ledger:
        store = DurableJobRecordStore(
            PILOT_JOB_RECORD_DIR,
            max_jobs=int(protocol["resource_budget"]["max_qpu_jobs"]),
            max_shots=int(protocol["resource_budget"]["max_total_qpu_shots"]),
            history_provenance={
                "scope": PILOT_EXPERIMENT_ID,
                "account_history_consulted": False,
                "basis": "repository files, configuration, and reports only",
                "prior_identity_usage": "usage_unknown",
            },
        )
        reports.append(
            {
                "ledger_path": str(PILOT_JOB_RECORD_DIR.relative_to(REPOSITORY_ROOT)),
                "ledger": store.ledger_summary(),
                "submission_blocked": True,
            }
        )
    if args.accept_canary_job_id:
        store = DurableJobRecordStore(
            PILOT_JOB_RECORD_DIR,
            max_jobs=int(protocol["resource_budget"]["max_qpu_jobs"]),
            max_shots=int(protocol["resource_budget"]["max_total_qpu_shots"]),
        )
        reports.append(
            {
                "canary_acceptance": store.accept_canary(
                    args.accept_canary_job_id, args.accepted_by
                )
            }
        )
    if args.execute_canary:
        if not args.authorize_usage_unknown_canary:
            require_submission_enabled(protocol, args.submit)
        elif protocol.get("submission_enabled") is not False:
            raise PilotPreflightError(
                "The exceptional Canary requires submission_enabled=false"
            )
        if args.backend is None or args.layout is None:
            raise PilotPreflightError(
                "Canary requires --backend and an explicitly selected --layout"
            )
        reports.append(
            {
                "canary_result": _execute_canary(
                    protocol,
                    backend_name=args.backend,
                    physical_layout=args.layout,
                    authorized_by=args.authorized_by,
                    authorization_declared=args.authorize_canary,
                    usage_unknown_exception_authorized=(
                        args.authorize_usage_unknown_canary
                    ),
                )
            }
        )
    if args.execute_pilot:
        require_submission_enabled(protocol, args.submit)
        if not args.backend or args.layout is None:
            raise PilotPreflightError(
                "Pilot execution requires --backend and an explicitly selected --layout"
            )
        reports.append(
            {
                "pilot_result": _execute_pilot(
                    protocol,
                    backend_name=args.backend,
                    physical_layout=args.layout,
                    canary_job_id=args.canary_job_id,
                    authorized_by=args.pilot_authorized_by,
                    authorization_declared=args.authorize_pilot,
                )
            }
        )
    if not reports:
        _build_parser().print_help()
        return 0
    _print_json(reports)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PilotPreflightError as exc:
        print(f"PRE-FLIGHT FAILED: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
