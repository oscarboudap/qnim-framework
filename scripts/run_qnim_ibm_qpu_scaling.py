"""Prepare or explicitly run the isolated QNIM IBM qubit-scaling experiment."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.ibm_credentials import get_ibm_quantum_token
from src.infrastructure.hardware_spsa_optimizer import (
    HardwareSPSAConfig,
    HardwareSPSAOptimizer,
)
from src.infrastructure.qnim_ibm_qpu_pilot import (
    DurableJobRecordStore,
    DurableSampler,
    SCALING_AUTHORIZATION_DIR,
    SCALING_AUTHORIZATION_PATH,
    SCALING_RESUME_AUTHORIZATION_PATH,
    PILOT_TRANSPILER_CONFIGURATION,
    PilotPreflightError,
    canonical_json_sha256,
    load_train_validation_splits,
    parameter_sha256,
    save_parameter_checkpoint,
    sha256_file,
    verify_parameter_checkpoint,
    write_json_metadata,
)
from src.infrastructure.qnim_ibm_qpu_scaling import (
    SCALING_EXPERIMENT_ID,
    SCALING_JOB_RECORD_DIR,
    SCALING_PROTOCOL_PATH,
    ScalingStepBatcher,
    build_validation_pub_manifest,
    create_scaling_submission_authorization,
    estimate_scaling_resources,
    load_scaling_protocol,
    require_scaling_submission,
    select_pca_features,
    select_stratified_indices,
    validate_scaling_layouts,
)


def _account_backend(protocol: Mapping[str, Any], token: str):
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=token,
        instance=protocol["backend"]["instance"],
    )
    backend = service.backend(protocol["backend"]["name"])
    status = backend.status()
    if not status.operational:
        raise PilotPreflightError(
            f"Backend {protocol['backend']['name']} is not operational"
        )
    if int(backend.num_qubits) < 20:
        raise PilotPreflightError("Backend has fewer than 20 physical qubits")
    return service, backend, status


def _calibration_summary(backend: Any, status: Any) -> dict[str, Any]:
    properties = backend.properties()
    if properties is None:
        raise PilotPreflightError("Backend calibration properties are unavailable")
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "backend": str(backend.name),
        "backend_version": getattr(backend, "backend_version", None),
        "operational": bool(status.operational),
        "pending_jobs": getattr(status, "pending_jobs", None),
        "last_update_date": str(properties.last_update_date),
    }


def _make_loss_fn(
    *,
    model: Mapping[str, Any],
    protocol: Mapping[str, Any],
    splits: Any,
    backend: Any,
    sampler_adapter: Any,
):
    from src.infrastructure.qiskit_vqc_trainer import _make_vqc_loss_fn

    architecture = protocol["architecture"]
    spsa = protocol["hardware_spsa"]
    n_qubits = int(model["logical_qubits"])
    return _make_vqc_loss_fn(
        X_train=splits.X_train,
        y_train=splits.y_train,
        n_qubits=n_qubits,
        n_features=int(model["input_dimension"]),
        shots=int(spsa["shots"]),
        mode="ibm",
        backend_sampler=sampler_adapter,
        ibm_backend=backend,
        remote_hardware=True,
        sampler_is_remote=True,
        batch_size_local=int(spsa["batch_size"]),
        hardware_shots=int(spsa["shots"]),
        hardware_batch_size=int(spsa["batch_size"]),
        feature_map_reps=int(architecture["feature_map_reps"]),
        ansatz_reps=int(architecture["ansatz_reps"]),
        entanglement=str(architecture["entanglement"]),
        readout_hidden_size=int(architecture["readout_hidden_size"]),
        random_seed=int(model["spsa_seed"]),
        readout_mode=str(architecture["readout_mode"]),
        initial_layout=list(model["physical_layout"]),
    )


def _evaluate_loss(
    batcher: ScalingStepBatcher,
    adapter: Any,
    loss_fn: Any,
    context: Mapping[str, Any],
    parameters: np.ndarray,
    indices: np.ndarray,
    shots: int,
) -> float:
    adapter.set_evaluation_context(context)
    try:
        loss = float(loss_fn.evaluate_batch(parameters, indices, shots))
        if not np.isfinite(loss):
            raise ValueError("Hardware SPSA loss is not finite")
        return loss
    except Exception as exc:
        batcher.abort_step(exc)
        raise


def _bootstrap_validation(
    y_true: np.ndarray,
    predictions: np.ndarray,
    *,
    seed: int = 314159,
    replicates: int = 10000,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    classes = np.unique(y_true)
    grouped = [np.flatnonzero(y_true == label) for label in classes]
    rng = np.random.default_rng(seed)
    samples = {
        "accuracy": np.empty(replicates),
        "balanced_accuracy": np.empty(replicates),
        "macro_f1": np.empty(replicates),
    }
    for replicate in range(replicates):
        indices = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in grouped]
        )
        truth = y_true[indices]
        predicted = predictions[indices]
        samples["accuracy"][replicate] = accuracy_score(truth, predicted)
        samples["balanced_accuracy"][replicate] = balanced_accuracy_score(
            truth, predicted
        )
        samples["macro_f1"][replicate] = f1_score(
            truth, predicted, labels=classes, average="macro", zero_division=0
        )
    return {
        name: {
            "lower_95": float(np.quantile(values, 0.025)),
            "upper_95": float(np.quantile(values, 0.975)),
            "replicates": replicates,
            "seed": seed,
            "method": "stratified paired-example bootstrap",
        }
        for name, values in samples.items()
    }


def _authorization_path(filename: str) -> Path:
    relative_path = Path(filename)
    if relative_path == Path("submission_authorization.json"):
        return SCALING_AUTHORIZATION_PATH
    if (
        not relative_path.is_absolute()
        and len(relative_path.parts) == 2
        and relative_path.parts[0] == "submission_authorizations"
        and ".." not in relative_path.parts
        and relative_path.suffix == ".json"
    ):
        return SCALING_AUTHORIZATION_DIR / relative_path.name
    raise PilotPreflightError("Run manifest contains an unsafe authorization path")


def _load_authorized_run(
    run_id: str,
    *,
    authorized_by: str,
    canary_job_id: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    if not run_id or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for character in run_id
    ):
        raise PilotPreflightError("Resume run ID contains unsafe filename characters")
    run_dir = SCALING_PROTOCOL_PATH.parent / "runs" / run_id
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise PilotPreflightError("Resume run manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("experiment_id") != SCALING_EXPERIMENT_ID
        or manifest.get("run_id") != run_id
        or manifest.get("protocol_hash") != sha256_file(SCALING_PROTOCOL_PATH)
        or manifest.get("test_accessed") is not False
        or manifest.get("simulator_used") is not False
    ):
        raise PilotPreflightError("Resume run manifest does not match the fixed protocol")
    authorization_path = _authorization_path(
        str(manifest.get("submission_authorization_file", ""))
    )
    if not authorization_path.is_file():
        raise PilotPreflightError("Resume authorization record is missing")
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    unsigned_authorization = {
        key: value
        for key, value in authorization.items()
        if key != "authorization_sha256"
    }
    if (
        canonical_json_sha256(unsigned_authorization)
        != authorization.get("authorization_sha256")
        or authorization.get("status") != "authorized_single_run"
        or authorization.get("experiment_id") != SCALING_EXPERIMENT_ID
        or authorization.get("run_id") != run_id
        or authorization.get("authorization_file")
        != manifest.get("submission_authorization_file")
        or authorization.get("authorization_id")
        != manifest.get("submission_authorization_id")
        or authorization.get("authorization_sha256")
        != manifest.get("submission_authorization_sha256")
        or authorization.get("authorized_by") != authorized_by.strip()
        or authorization.get("canary_job_id") != canary_job_id
    ):
        raise PilotPreflightError("Resume authorization does not match its run manifest")
    return run_dir, manifest, authorization


def _validate_step_one_recovery(
    run_id: str,
    run_dir: Path,
    store: DurableJobRecordStore,
    protocol: Mapping[str, Any],
    authorization: Mapping[str, Any],
) -> dict[str, Any]:
    records = store._records_locked()
    if len(records) != 1:
        raise PilotPreflightError(
            "Recovery requires exactly one persisted scaling job and no other jobs"
        )
    record = records[0]
    if (
        record.get("experiment_id") != SCALING_EXPERIMENT_ID
        or record.get("run_id") != run_id
        or record.get("phase") != "scaling_training"
        or record.get("status") != "evaluation_incomplete"
        or int(record.get("optimizer_state", {}).get("step", 0)) != 1
        or int(record.get("pubs", 0)) != 32
        or int(record.get("shots_per_pub", 0)) != 128
        or int(record.get("shots", 0)) != 4096
        or not record.get("job_id")
        or record.get("submission_authorization_id")
        != authorization.get("authorization_id")
        or record.get("submission_authorization_sha256")
        != authorization.get("authorization_sha256")
        or record.get("submission_authorization_file")
        != authorization.get("authorization_file")
    ):
        raise PilotPreflightError("The first SPSA job is not in recoverable state")
    if not store._record_result_is_hash_verified(record):
        raise PilotPreflightError("The first SPSA job result is not hash-verified")
    result_path = (store.directory / str(record["result_file"])).resolve()
    if result_path.parent != (store.directory / "results").resolve():
        raise PilotPreflightError("The first SPSA result file is outside the ledger")
    result_rows = json.loads(result_path.read_text(encoding="utf-8"))
    if not isinstance(result_rows, list) or len(result_rows) != 32:
        raise PilotPreflightError("The first SPSA job did not return 32 PUB results")
    if any(
        not isinstance(row, dict)
        or not row
        or any(
            not isinstance(count, int) or isinstance(count, bool) or count < 0
            for count in row.values()
        )
        or sum(row.values()) != 128
        for row in result_rows
    ):
        raise PilotPreflightError("The first SPSA PUB result has invalid shot counts")

    manifest = record.get("pub_manifest")
    expected_models = {
        str(model["model_id"]): model for model in protocol["models"]
    }
    if not isinstance(manifest, list) or len(manifest) != 32:
        raise PilotPreflightError("The first SPSA job manifest is incomplete")
    sample_indices = {}
    for model_id in expected_models:
        for sign in ("plus", "minus"):
            entries = [
                entry
                for entry in manifest
                if entry.get("model_id") == model_id
                and entry.get("spsa_sign") == sign
            ]
            if (
                len(entries) != 4
                or any(
                    int(entry.get("spsa_step", 0)) != 1
                    or int(entry.get("shots", 0)) != 128
                    or int(entry.get("logical_qubits", 0))
                    != int(expected_models[model_id]["logical_qubits"])
                    for entry in entries
                )
            ):
                raise PilotPreflightError("The first SPSA PUB manifest is inconsistent")
            sample_indices[(model_id, sign)] = [
                int(entry["example_index"]) for entry in entries
            ]
    distinct_batches = {
        tuple(indices) for indices in sample_indices.values()
    }
    if len(distinct_batches) != 1:
        raise PilotPreflightError("The first SPSA job used different model minibatches")

    losses_path = run_dir / "step_1_losses.json"
    if not losses_path.is_file():
        raise PilotPreflightError("The first SPSA loss record is missing")
    losses = json.loads(losses_path.read_text(encoding="utf-8"))
    if losses.get("step") != 1 or set(losses.get("models", {})) != set(
        expected_models
    ):
        raise PilotPreflightError("The first SPSA loss record is incomplete")
    shared_indices = next(iter(distinct_batches))
    for model_id, model_losses in losses["models"].items():
        if (
            model_losses.get("sample_indices") != list(shared_indices)
            or not np.isfinite(float(model_losses.get("loss_plus", np.nan)))
            or not np.isfinite(float(model_losses.get("loss_minus", np.nan)))
        ):
            raise PilotPreflightError("The first SPSA losses do not match its PUBs")
    return {
        "record": record,
        "record_path": store.directory / f"{record['record_id']}.json",
        "losses": losses["models"],
        "sample_indices": list(shared_indices),
    }


def _make_job_metadata(
    *,
    protocol: Mapping[str, Any],
    run_id: str,
    provenance: Mapping[str, Any],
    model: Mapping[str, Any],
    calibration: Mapping[str, Any],
    phase: str,
    parameter_hash: str,
    pub_manifest: list[dict[str, Any]],
    canary_job_id: str,
    authorization: Mapping[str, Any],
) -> dict[str, Any]:
    layout = list(model["physical_layout"])
    resume_authorization = authorization.get("resume_authorization", {})
    return {
        "run_id": run_id,
        "experiment_id": SCALING_EXPERIMENT_ID,
        "protocol_hash": sha256_file(SCALING_PROTOCOL_PATH),
        "dataset_hashes": provenance["file_sha256"],
        "dataset_provenance": dict(provenance),
        "pca_hash": provenance.get("pca_sha256"),
        "parameter_hash": parameter_hash,
        "logical_qubits": int(model["logical_qubits"]),
        "model_id": str(model["model_id"]),
        "model_seed": int(model["initialization_seed"]),
        "spsa_seed": int(model["spsa_seed"]),
        "backend": protocol["backend"]["name"],
        "instance": protocol["backend"]["instance"],
        "physical_layout": layout,
        "transpiler_configuration": {
            **PILOT_TRANSPILER_CONFIGURATION,
            "initial_layout": layout,
        },
        "phase": phase,
        "authorized_by": authorization["authorized_by"],
        "submission_authorization_id": authorization["authorization_id"],
        "submission_authorization_sha256": authorization["authorization_sha256"],
        "submission_authorization_run_id": authorization["run_id"],
        "submission_authorization_file": authorization.get(
            "authorization_file", "submission_authorization.json"
        ),
        "submission_authorization_resume_id": resume_authorization.get(
            "resume_authorization_id"
        ),
        "submission_authorization_resume_sha256": resume_authorization.get(
            "resume_authorization_sha256"
        ),
        "job_tags": [
            SCALING_EXPERIMENT_ID,
            phase,
            *(
                [f"model-{str(model['model_id']).lower()}"]
                if phase == "scaling_validation"
                else []
            ),
        ],
        "canary_job_id": canary_job_id,
        "optimizer_state": {
            "optimizer": "HardwareSPSAOptimizer",
            "steps_completed": 0,
        },
        "random_seed": int(model["spsa_seed"]),
        "sampling_policy": {},
        "calibration_metadata": dict(calibration),
        "pub_manifest": pub_manifest,
    }


def _run_hardware_experiment(
    protocol: dict[str, Any],
    *,
    submit_requested: bool,
    authorized_by: str,
    canary_job_id: str,
    resume_authorization_id: str | None,
    resume_run_id: str | None,
    fresh_run: bool,
) -> dict[str, Any]:
    from qiskit_ibm_runtime import SamplerV2

    from src.infrastructure.qiskit_vqc_trainer import QiskitVQCTrainer
    from src.infrastructure.qnim_ibm_qpu_pilot import (
        load_train_validation_splits,
    )

    token = get_ibm_quantum_token()
    if not token:
        raise PilotPreflightError("IBM credential is unavailable")
    recovery = None
    existing_manifest = None
    if resume_run_id:
        run_dir, existing_manifest, authorization = _load_authorized_run(
            resume_run_id,
            authorized_by=authorized_by,
            canary_job_id=canary_job_id,
        )
        resume_authorization = None
        if SCALING_RESUME_AUTHORIZATION_PATH.is_file():
            saved_resume = json.loads(
                SCALING_RESUME_AUTHORIZATION_PATH.read_text(encoding="utf-8")
            )
            if saved_resume.get("parent_authorization_id") == authorization.get(
                "authorization_id"
            ):
                unsigned_resume = {
                    key: value
                    for key, value in saved_resume.items()
                    if key != "resume_authorization_sha256"
                }
                if (
                    canonical_json_sha256(unsigned_resume)
                    != saved_resume.get("resume_authorization_sha256")
                    or saved_resume.get("status") != "resume_claimed"
                    or saved_resume.get("run_id") != resume_run_id
                    or saved_resume.get("experiment_id") != SCALING_EXPERIMENT_ID
                    or saved_resume.get("authorized_by") != authorized_by.strip()
                    or saved_resume.get("prior_job_records") != 0
                    or saved_resume.get("scope") != authorization.get("scope")
                ):
                    raise PilotPreflightError(
                        "The matching resume authorization is invalid"
                    )
                resume_authorization = saved_resume
                authorization = {
                    **authorization,
                    "resume_authorization": resume_authorization,
                }
                resume_authorization_id = str(authorization["authorization_id"])
            else:
                resume_authorization_id = None
        else:
            resume_authorization_id = None
        fresh_run = authorization.get("authorization_kind") == "fresh"
    else:
        authorization = create_scaling_submission_authorization(
            protocol,
            submit_requested=submit_requested,
            authorized_by=authorized_by,
            canary_job_id=canary_job_id,
            resume_authorization_id=resume_authorization_id,
            fresh_run=fresh_run,
        )
    resources = estimate_scaling_resources(protocol)
    require_scaling_submission(
        protocol,
        submit_requested=submit_requested,
        authorized_by=authorized_by,
        canary_job_id=canary_job_id,
        authorization=authorization,
        resume_authorization_id=resume_authorization_id,
        fresh_run=fresh_run,
    )

    store = DurableJobRecordStore(
        SCALING_JOB_RECORD_DIR,
        max_jobs=int(protocol["resource_budget"]["scaling_jobs"]),
        max_pubs=int(protocol["resource_budget"]["scaling_pubs"]),
        max_shots=int(protocol["resource_budget"]["scaling_shots"]),
        initial_history_status="usage_unknown",
    )
    if resume_run_id:
        if (
            resume_run_id != authorization.get("run_id")
            or run_dir != SCALING_PROTOCOL_PATH.parent / "runs" / resume_run_id
            or (run_dir / "recovery_step_1.json").exists()
        ):
            raise PilotPreflightError(
                "The requested recovery is not the authorized unused run continuation"
            )
        recovery = _validate_step_one_recovery(
            resume_run_id, run_dir, store, protocol, authorization
        )
        if (
            sum(int(record.get("shots", 0)) for record in store._records_locked())
            != 4096
            or sum(int(record.get("pubs", 0)) for record in store._records_locked())
            != 32
        ):
            raise PilotPreflightError(
                "The recovered run has unexpected prior QPU resource usage"
            )
        existing_job_ids = [
            str(record["job_id"]) for record in store._records_locked()
        ]
        if len(existing_job_ids) != 1 or existing_job_ids[0] != recovery[
            "record"
        ]["job_id"]:
            raise PilotPreflightError("The recovered run has unexpected job history")

    _, backend, backend_status = _account_backend(protocol, token)
    layout_report = validate_scaling_layouts(backend, protocol)
    calibration = _calibration_summary(backend, backend_status)

    dataset_dir = REPOSITORY_ROOT / protocol["dataset"]["relative_path"]
    splits, provenance = load_train_validation_splits(
        dataset_dir, protocol, REPOSITORY_ROOT
    )
    input_dimensions = {
        int(model["input_dimension"]) for model in protocol["models"]
    }
    if len(input_dimensions) != 1:
        raise PilotPreflightError("Scaling models must share one PCA input dimension")
    input_dimension = input_dimensions.pop()
    scaling_splits = SimpleNamespace(
        X_train=select_pca_features(splits.X_train, input_dimension),
        y_train=splits.y_train,
        X_val=select_pca_features(splits.X_val, input_dimension),
        y_val=splits.y_val,
    )
    validation_indices = select_stratified_indices(
        splits.y_val,
        examples=int(protocol["validation"]["examples"]),
        seed=int(protocol["validation"]["seed"]),
    )
    run_id = str(authorization["run_id"])
    run_dir = SCALING_PROTOCOL_PATH.parent / "runs" / run_id
    if recovery is None:
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json_metadata(
            run_dir / "run_manifest.json",
            {
            "experiment_id": SCALING_EXPERIMENT_ID,
            "run_id": run_id,
            "protocol_hash": sha256_file(SCALING_PROTOCOL_PATH),
            "dataset_provenance": provenance,
            "models": protocol["models"],
            "pca_components_used": input_dimension,
            "pca_component_indices": list(range(input_dimension)),
            "hardware_spsa": protocol["hardware_spsa"],
            "validation": protocol["validation"],
            "validation_indices": validation_indices.tolist(),
            "resource_estimate": resources,
            "backend": protocol["backend"],
            "layout_preflight": layout_report,
            "calibration_metadata": calibration,
            "canary_job_id": canary_job_id,
            "authorized_by": authorized_by.strip(),
            "authorized_at": authorization["authorized_at"],
            "submission_authorization_id": authorization["authorization_id"],
            "submission_authorization_file": authorization.get(
                "authorization_file", "submission_authorization.json"
            ),
            "submission_authorization_sha256": authorization[
                "authorization_sha256"
            ],
            "submission_authorization_resume": authorization.get(
                "resume_authorization"
            ),
            "test_accessed": False,
            "simulator_used": False,
            },
        )
    else:
        expected_indices = validation_indices.tolist()
        if (
            existing_manifest.get("dataset_provenance") != provenance
            or existing_manifest.get("models") != protocol["models"]
            or existing_manifest.get("pca_components_used") != input_dimension
            or existing_manifest.get("pca_component_indices")
            != list(range(input_dimension))
            or existing_manifest.get("hardware_spsa") != protocol["hardware_spsa"]
            or existing_manifest.get("validation") != protocol["validation"]
            or existing_manifest.get("validation_indices") != expected_indices
            or existing_manifest.get("backend") != protocol["backend"]
            or existing_manifest.get("submission_authorization_id")
            != authorization["authorization_id"]
            or existing_manifest.get("submission_authorization_sha256")
            != authorization["authorization_sha256"]
            or existing_manifest.get("test_accessed") is not False
            or existing_manifest.get("simulator_used") is not False
        ):
            raise PilotPreflightError(
                "Existing run manifest differs from the current data or fixed protocol"
            )
        if any(
            (run_dir / filename).exists()
            for filename in (
                "step_2_losses.json",
                "step_3_losses.json",
                "step_4_losses.json",
                "step_5_losses.json",
                "validation_qnim8.json",
                "validation_qnim12.json",
                "validation_qnim16.json",
                "validation_qnim20.json",
                "final_summary.json",
            )
        ):
            raise PilotPreflightError(
                "Later SPSA or validation artifacts already exist; recovery is blocked"
            )
    runtime_sampler = SamplerV2(mode=backend)
    training_models = protocol["models"]
    largest_model = training_models[-1]
    run_metadata = _make_job_metadata(
        protocol=protocol,
        run_id=run_id,
        provenance=provenance,
        model=largest_model,
        calibration=calibration,
        phase="scaling_training",
        parameter_hash=parameter_sha256(
            np.concatenate(
                [
                    np.asarray(
                        [
                            model["logical_qubits"],
                            model["initialization_seed"],
                            model["spsa_seed"],
                        ],
                        dtype=float,
                    )
                    for model in training_models
                ]
            )
        ),
        pub_manifest=[],
        canary_job_id=canary_job_id,
        authorization=authorization,
    )
    training_sampler = DurableSampler(
        runtime_sampler,
        store,
        run_metadata,
        defer_success_finalization=True,
        initial_sequence=1 if recovery is not None else 0,
    )
    batcher = ScalingStepBatcher(
        training_models,
        training_sampler,
        store,
        batch_size=int(protocol["hardware_spsa"]["batch_size"]),
        shots=int(protocol["hardware_spsa"]["shots"]),
    )

    states = {}
    recovered_step_updates = {}
    architecture = protocol["architecture"]
    spsa_config = protocol["hardware_spsa"]
    for model in training_models:
        trainer = QiskitVQCTrainer(
            mode="ibm",
            token=token,
            backend_name=str(protocol["backend"]["name"]),
            ibm_instance=str(protocol["backend"]["instance"]),
            hardware_shots=int(spsa_config["shots"]),
            hardware_batch_size=int(spsa_config["batch_size"]),
            hardware_finetune_steps=int(spsa_config["steps"]),
            n_hw_validation=int(protocol["validation"]["examples"]),
            shots_validation=int(protocol["validation"]["shots"]),
            random_seed=int(protocol["validation"]["seed"]),
            feature_map_reps=int(architecture["feature_map_reps"]),
            ansatz_reps=int(architecture["ansatz_reps"]),
            entanglement=str(architecture["entanglement"]),
            learning_rate=float(spsa_config["learning_rate"]),
            readout_hidden_size=int(architecture["readout_hidden_size"]),
            readout_mode=str(architecture["readout_mode"]),
        )
        parameters = trainer.initialize_hardware_parameters(
            n_qubits=int(model["logical_qubits"]),
            n_features=int(model["input_dimension"]),
            n_classes=int(architecture["classes"]),
            seed=int(model["initialization_seed"]),
        )
        plus_adapter = batcher.adapter(str(model["model_id"]), "plus")
        minus_adapter = batcher.adapter(str(model["model_id"]), "minus")
        plus_loss = _make_loss_fn(
            model=model,
            protocol=protocol,
            splits=scaling_splits,
            backend=backend,
            sampler_adapter=plus_adapter,
        )
        minus_loss = _make_loss_fn(
            model=model,
            protocol=protocol,
            splits=scaling_splits,
            backend=backend,
            sampler_adapter=minus_adapter,
        )
        optimizer = HardwareSPSAOptimizer(
            HardwareSPSAConfig(
                steps=int(spsa_config["steps"]),
                learning_rate=float(spsa_config["learning_rate"]),
                perturbation=float(spsa_config["perturbation"]),
                alpha=float(spsa_config["alpha"]),
                gamma=float(spsa_config["gamma"]),
                seed=int(model["spsa_seed"]),
                reference_every=0,
            )
        )
        model_id = str(model["model_id"])
        rng = np.random.default_rng(int(model["spsa_seed"]))
        loss_history = []
        if recovery is not None:
            checkpoint_name = f"{model_id.lower().replace('-', '')}_initial"
            initial_metadata = verify_parameter_checkpoint(run_dir, checkpoint_name)
            initial_path = run_dir / f"{checkpoint_name}.npz"
            with np.load(initial_path, allow_pickle=False) as archive:
                checkpoint_parameters = archive["parameters"]
            if (
                initial_metadata.get("experiment_id") != SCALING_EXPERIMENT_ID
                or initial_metadata.get("model_id") != model_id
                or initial_metadata.get("logical_qubits")
                != model["logical_qubits"]
                or initial_metadata.get("initialization_seed")
                != model["initialization_seed"]
                or parameter_sha256(checkpoint_parameters)
                != parameter_sha256(parameters)
            ):
                raise PilotPreflightError(
                    f"{model_id} initial checkpoint does not match deterministic initialization"
                )
            step_name = f"{model_id.lower().replace('-', '')}_step_1"
            step_metadata = verify_parameter_checkpoint(run_dir, step_name)
            step_path = run_dir / f"{step_name}.npz"
            with np.load(step_path, allow_pickle=False) as archive:
                step_parameters = archive["parameters"]
            if (
                step_metadata.get("experiment_id") != SCALING_EXPERIMENT_ID
                or step_metadata.get("model_id") != model_id
                or step_metadata.get("logical_qubits") != model["logical_qubits"]
                or step_metadata.get("spsa_seed") != model["spsa_seed"]
                or step_metadata.get("steps_completed") != 1
            ):
                raise PilotPreflightError(
                    f"{model_id} step-1 checkpoint metadata is inconsistent"
                )
            delta = rng.choice(np.array([-1.0, 1.0]), size=parameters.size)
            c_k = float(spsa_config["perturbation"])
            plus_parameters = parameters + c_k * delta
            minus_parameters = parameters - c_k * delta
            model_losses = recovery["losses"][model_id]
            updated_parameters = optimizer.propose_update(
                parameters,
                delta,
                float(model_losses["loss_plus"]),
                float(model_losses["loss_minus"]),
                1,
            )
            recorded_optimizer_models = {
                item.get("model_id"): item
                for item in recovery["record"]["optimizer_state"].get("models", [])
            }
            recorded_optimizer_model = recorded_optimizer_models.get(model_id)
            if (
                recorded_optimizer_model is None
                or recorded_optimizer_model.get("plus_parameters_sha256")
                != parameter_sha256(plus_parameters)
                or recorded_optimizer_model.get("minus_parameters_sha256")
                != parameter_sha256(minus_parameters)
                or parameter_sha256(updated_parameters)
                != parameter_sha256(step_parameters)
            ):
                raise PilotPreflightError(
                    f"{model_id} step-1 SPSA update cannot be reproduced from its evidence"
                )
            parameters = step_parameters
            loss_history.append(
                float(
                    (float(model_losses["loss_plus"]) + float(model_losses["loss_minus"]))
                    / 2.0
                )
            )
            recovered_step_updates[model_id] = {
                "loss_plus": float(model_losses["loss_plus"]),
                "loss_minus": float(model_losses["loss_minus"]),
                "spsa_delta_sha256": parameter_sha256(delta),
                "updated_parameters_sha256": parameter_sha256(parameters),
                "steps_completed": 1,
            }
        states[str(model["model_id"])] = {
            "model": model,
            "trainer": trainer,
            "parameters": parameters,
            "optimizer": optimizer,
            "rng": rng,
            "plus_adapter": plus_adapter,
            "minus_adapter": minus_adapter,
            "plus_loss": plus_loss,
            "minus_loss": minus_loss,
            "loss_history": loss_history,
        }
        if recovery is None:
            save_parameter_checkpoint(
                run_dir,
                f"{model_id.lower().replace('-', '')}_initial",
                parameters,
                {
                    "experiment_id": SCALING_EXPERIMENT_ID,
                    "model_id": model_id,
                    "logical_qubits": model["logical_qubits"],
                    "initialization_seed": model["initialization_seed"],
                    "parameter_sha256": parameter_sha256(parameters),
                },
            )

    batch_size = int(spsa_config["batch_size"])
    shots = int(spsa_config["shots"])
    steps = int(spsa_config["steps"])
    minibatch_rng = np.random.default_rng(int(spsa_config["minibatch_seed"]))
    training_job_ids = []
    first_step = 1
    if recovery is not None:
        recovered_batch = minibatch_rng.choice(
            len(splits.X_train), size=batch_size, replace=False
        )
        if recovered_batch.tolist() != recovery["sample_indices"]:
            raise PilotPreflightError(
                "The saved step-1 minibatch does not match the fixed seed sequence"
            )
        marker_path = run_dir / "recovery_step_1.json"
        write_json_metadata(
            marker_path,
            {
                "experiment_id": SCALING_EXPERIMENT_ID,
                "run_id": run_id,
                "authorization_id": authorization["authorization_id"],
                "resume_authorization_id": (
                    authorization.get("resume_authorization", {}).get(
                        "resume_authorization_id"
                    )
                ),
                "recovery_scope": {
                    "max_additional_jobs": 8,
                    "max_additional_pubs": 388,
                    "max_additional_shots": 49_664,
                    "allowed_work": "SPSA steps 2-5 and validation only",
                    "authorized_by": authorized_by.strip(),
                },
                "authorized_by": authorized_by.strip(),
                "recovered_step": 1,
                "source_job_id": recovery["record"]["job_id"],
                "source_result_sha256": recovery["record"]["result_sha256"],
                "result_hash_verified": True,
                "replayed_existing_qpu_job": False,
                "remaining_jobs": 8,
                "remaining_pubs": 388,
                "remaining_shots": 49_664,
                "test_accessed": False,
                "simulator_used": False,
            },
        )
        store.finalize_success(
            recovery["record_path"],
            {
                "spsa_model_updates": recovered_step_updates,
                "steps_completed": 1,
            },
        )
        training_job_ids.append(str(recovery["record"]["job_id"]))
        first_step = 2
    with ThreadPoolExecutor(max_workers=len(training_models) * 2) as executor:
        for step in range(first_step, steps + 1):
            batcher.begin_step(step)
            indices = minibatch_rng.choice(
                len(splits.X_train), size=batch_size, replace=False
            )
            evaluations = {}
            deltas = {}
            futures = {}
            for model_id, state in states.items():
                rng = state["rng"]
                delta = rng.choice(np.array([-1.0, 1.0]), size=state["parameters"].size)
                deltas[model_id] = delta
                c_k = float(spsa_config["perturbation"]) / (
                    step ** float(spsa_config["gamma"])
                )
                plus_parameters = state["parameters"] + c_k * delta
                minus_parameters = state["parameters"] - c_k * delta
                for sign, parameters, adapter, loss_fn in (
                    ("plus", plus_parameters, state["plus_adapter"], state["plus_loss"]),
                    ("minus", minus_parameters, state["minus_adapter"], state["minus_loss"]),
                ):
                    context = {
                        "step": step,
                        "sample_indices": indices.tolist(),
                        "parameters_sha256": parameter_sha256(parameters),
                    }
                    key = (model_id, sign)
                    futures[key] = executor.submit(
                        _evaluate_loss,
                        batcher,
                        adapter,
                        loss_fn,
                        context,
                        parameters,
                        indices,
                        shots,
                    )
                    evaluations[key] = {
                        "sample_indices": indices.tolist(),
                        "parameters_sha256": context["parameters_sha256"],
                    }
            try:
                losses = {key: future.result() for key, future in futures.items()}
            except Exception:
                batcher.abort_step(RuntimeError(f"SPSA step {step} failed"))
                raise

            step_updates = {}
            for model_id, state in states.items():
                loss_plus = losses[(model_id, "plus")]
                loss_minus = losses[(model_id, "minus")]
                state["parameters"] = state["optimizer"].propose_update(
                    state["parameters"],
                    deltas[model_id],
                    loss_plus,
                    loss_minus,
                    step,
                )
                state["loss_history"].append(
                    float((loss_plus + loss_minus) / 2.0)
                )
                save_parameter_checkpoint(
                    run_dir,
                    f"{model_id.lower().replace('-', '')}_step_{step}",
                    state["parameters"],
                    {
                        "experiment_id": SCALING_EXPERIMENT_ID,
                        "model_id": model_id,
                        "logical_qubits": state["model"]["logical_qubits"],
                        "spsa_seed": state["model"]["spsa_seed"],
                        "steps_completed": step,
                        "parameter_sha256": parameter_sha256(
                            state["parameters"]
                        ),
                    },
                )
                step_updates[model_id] = {
                    "loss_plus": loss_plus,
                    "loss_minus": loss_minus,
                    "spsa_delta_sha256": parameter_sha256(deltas[model_id]),
                    "updated_parameters_sha256": parameter_sha256(
                        state["parameters"]
                    ),
                    "steps_completed": step,
                }
            write_json_metadata(
                run_dir / f"step_{step}_losses.json",
                {
                    "step": step,
                    "models": {
                        model_id: {
                            "loss_plus": losses[(model_id, "plus")],
                            "loss_minus": losses[(model_id, "minus")],
                            "sample_indices": evaluations[
                                (model_id, "plus")
                            ]["sample_indices"],
                        }
                        for model_id in states
                    },
                },
            )
            batcher.finalize_step(
                {
                    "spsa_model_updates": step_updates,
                    "steps_completed": step,
                }
            )
            record_path = training_sampler.last_record_path
            if record_path is None:
                raise PilotPreflightError("SPSA step has no durable job record")
            training_job_ids.append(
                json.loads(record_path.read_text(encoding="utf-8"))["job_id"]
            )

    validation_splits = SimpleNamespace(
        X_train=scaling_splits.X_train,
        y_train=splits.y_train,
        X_val=scaling_splits.X_val[validation_indices],
        y_val=np.asarray(splits.y_val)[validation_indices],
        n_classes=len(np.unique(splits.y_train)),
    )
    validation_reports = {}
    for model in protocol["models"]:
        model_id = str(model["model_id"])
        state = states[model_id]
        validation_metadata = _make_job_metadata(
            protocol=protocol,
            run_id=f"{run_id}-{model_id.lower().replace('-', '')}-validation",
            provenance=provenance,
            model=model,
            calibration=calibration,
            phase="scaling_validation",
            parameter_hash=parameter_sha256(state["parameters"]),
            pub_manifest=build_validation_pub_manifest(
                model,
                validation_indices.tolist(),
                shots=int(protocol["validation"]["shots"]),
            ),
            canary_job_id=canary_job_id,
            authorization=authorization,
        )
        validation_metadata.update(
            {
                "defer_success_finalization": True,
                "optimizer_state": {
                    "optimizer": "HardwareSPSAOptimizer",
                    "steps_completed": steps,
                },
                "sampling_policy": {
                    "split": "validation",
                    "selected_indices": validation_indices.tolist(),
                    "shots_per_circuit": int(protocol["validation"]["shots"]),
                    "zne_scale_factors": [1],
                },
            }
        )
        state["trainer"]._validate_on_ibm(
            state["parameters"],
            validation_splits,
            int(model["logical_qubits"]),
            int(model["input_dimension"]),
            use_zne=False,
            physical_layout=model["physical_layout"],
            job_record_store=store,
            job_record_metadata=validation_metadata,
        )
        validation = state["trainer"].last_ibm_validation
        if validation is None:
            raise RuntimeError(f"{model_id} validation produced no metrics")
        from sklearn.metrics import classification_report, confusion_matrix

        y_true = np.asarray(validation["y_true"], dtype=int)
        y_pred = np.asarray(validation["y_pred"], dtype=int)
        validation_report = {
            **validation,
            "model_id": model_id,
            "logical_qubits": int(model["logical_qubits"]),
            "validation_indices": validation_indices.tolist(),
            "confusion_matrix": confusion_matrix(
                y_true, y_pred, labels=np.arange(int(protocol["architecture"]["classes"]))
            ).tolist(),
            "per_class": classification_report(
                y_true,
                y_pred,
                labels=np.arange(int(protocol["architecture"]["classes"])),
                output_dict=True,
                zero_division=0,
            ),
            "bootstrap_uncertainty": _bootstrap_validation(
                y_true,
                y_pred,
            ),
        }
        validation_reports[model_id] = validation_report
        write_json_metadata(
            run_dir / f"validation_{model_id.lower().replace('-', '')}.json",
            validation_report,
        )

    summary = {
        "experiment_id": SCALING_EXPERIMENT_ID,
        "run_id": run_id,
        "training_job_ids": training_job_ids,
        "validation": {
            model_id: report["job_ids"]
            for model_id, report in validation_reports.items()
        },
        "models": {
            model_id: {
                "loss_history": state["loss_history"],
                "final_parameter_sha256": parameter_sha256(state["parameters"]),
                "validation_metrics": validation_reports[model_id][
                    "validation_metrics"
                ],
            }
            for model_id, state in states.items()
        },
        "resource_estimate": resources,
        "canary_job_id": canary_job_id,
        "test_accessed": False,
        "simulator_used": False,
    }
    write_json_metadata(run_dir / "final_summary.json", summary)
    return summary


def _preflight_layouts() -> dict[str, Any]:
    protocol = load_scaling_protocol()
    token = get_ibm_quantum_token()
    if not token:
        raise PilotPreflightError("IBM credential is unavailable")
    _, backend, status = _account_backend(protocol, token)
    layouts = validate_scaling_layouts(backend, protocol)
    return {
        "backend": str(backend.name),
        "operational": bool(status.operational),
        "pending_jobs": getattr(status, "pending_jobs", None),
        "physical_qubits": int(backend.num_qubits),
        "layouts": layouts,
        "sampler_created": False,
        "job_submitted": False,
        "dataset_loaded": False,
        "test_accessed": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-layouts", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--authorize-scaling", action="store_true")
    parser.add_argument("--resume-authorization-id", default="")
    parser.add_argument("--resume-run-id", default="")
    parser.add_argument("--authorize-fresh-run", action="store_true")
    parser.add_argument("--authorized-by", default="")
    parser.add_argument("--canary-job-id", default="")
    args = parser.parse_args(argv)
    try:
        protocol = load_scaling_protocol()
        if args.preflight_layouts:
            print(json.dumps(_preflight_layouts(), indent=2))
            return 0
        if not args.authorize_scaling:
            raise PilotPreflightError(
                "Scaling execution requires --authorize-scaling"
            )
        if args.resume_run_id and (
            args.resume_authorization_id or args.authorize_fresh_run
        ):
            raise PilotPreflightError(
                "Existing-run recovery cannot create or claim another authorization"
            )
        result = _run_hardware_experiment(
            protocol,
            submit_requested=args.submit,
            authorized_by=args.authorized_by,
            canary_job_id=args.canary_job_id,
            resume_authorization_id=args.resume_authorization_id or None,
            resume_run_id=args.resume_run_id or None,
            fresh_run=args.authorize_fresh_run,
        )
        print(json.dumps(result, indent=2, default=str))
        return 0
    except PilotPreflightError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
