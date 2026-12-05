"""Run the budget-approved Q10/Q14/Q16 physical integer-scaling campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import qpy

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
    / "q8_to_q16_integer_sweep"
)
BACKEND_NAME = "ibm_marrakesh"
INSTANCE_NAME = "open-instance"
MODEL_ORDER = ("Q10_50", "Q14_50", "Q16_50")
COMPILED_MODEL_COUNT = 7
N_EXAMPLES = 260
PUBS_PER_MODEL = 780
SHOTS_PER_PUB = 128

from prepare_qnim_physical_scaling import (  # noqa: E402
    _calibration_maps,
    _check_calibration,
    _current_target_snapshot,
    _load_dataset_and_models,
    _connect_runtime,
)
from src.infrastructure.qiskit_vqc_trainer import _extract_runtime_counts  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _write_json_new(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            payload,
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
        )
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _append_ledger(path: Path, event: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(event, sort_keys=True, allow_nan=False, default=_json_default)
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative_path(root: Path, relative: str) -> Path:
    path = (root / relative.replace("\\", os.sep).replace("/", os.sep)).resolve()
    if root.resolve() not in path.parents:
        raise ValueError(f"Prepared artifact escapes campaign directory: {relative}")
    return path


def _verify_prepared_campaign() -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], np.ndarray, dict[str, Any]
]:
    model_manifest = _load_json(CAMPAIGN_DIR / "QNIM_SCALING_MODEL_MANIFEST.json")
    circuit_manifest = _load_json(CAMPAIGN_DIR / "QNIM_SCALING_CIRCUIT_MANIFEST.json")
    integrity = _load_json(CAMPAIGN_DIR / "QNIM_SCALING_INTEGRITY.json")
    preflight = _load_json(CAMPAIGN_DIR / "QNIM_SCALING_PREFLIGHT.json")
    resource_usage = _load_json(CAMPAIGN_DIR / "QNIM_SCALING_RESOURCE_USAGE.json")
    ledger_path = CAMPAIGN_DIR / "QNIM_SCALING_JOB_LEDGER.jsonl"

    if (
        integrity.get("jobs_submitted") is not False
        or integrity.get("sampler_initialized") is not False
        or integrity.get("test_accessed") is not False
        or model_manifest.get("test_accessed") is not False
        or preflight.get("sampler_initialized") is not False
        or preflight.get("sampler_run_called") is not False
    ):
        raise RuntimeError("Prepared campaign integrity is not submission-pristine")
    prepared_events = [
        json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()
    ]
    if (
        len(prepared_events) != 1
        or prepared_events[0].get("event") != "PREFLIGHT_COMPLETE"
        or prepared_events[0].get("no_jobs_submitted") is not True
    ):
        raise RuntimeError("Preparation ledger contains unexpected execution activity")
    executions = CAMPAIGN_DIR / "executions"
    lock_path = CAMPAIGN_DIR / "execution_campaign.lock"
    resume_run_dir = None
    if lock_path.exists():
        lock = _load_json(lock_path)
        resume_run_dir = executions / lock["run_id"]
        run_dirs = list(executions.iterdir()) if executions.exists() else []
        if run_dirs != [resume_run_dir]:
            raise FileExistsError("Execution lock and run directory do not reconcile")
        resume_ledger = resume_run_dir / "SUBMISSION_LEDGER.jsonl"
        events = [
            json.loads(line)
            for line in resume_ledger.read_text(encoding="utf-8").splitlines()
        ]
        resume_preflight = _load_json(resume_run_dir / "EXECUTION_PREFLIGHT.json")
        if (
            [(event.get("event"), event.get("job_id")) for event in events]
            != [("CAMPAIGN_STARTED", None)]
            or resume_preflight.get("sampler_initialized") is not False
            or resume_preflight.get("jobs_submitted") is not False
            or {path.name for path in resume_run_dir.iterdir()}
            != {"EXECUTION_PREFLIGHT.json", "SUBMISSION_LEDGER.jsonl", "calibration", "raw_counts"}
            or any((resume_run_dir / "calibration").iterdir())
            or any((resume_run_dir / "raw_counts").iterdir())
        ):
            raise FileExistsError(
                "A prior execution may have reached submission; reconcile it manually"
            )
    elif executions.exists() and any(executions.iterdir()):
        raise FileExistsError("Execution artifacts exist without a valid lock; refusing duplicate run")

    expected_plan = list(MODEL_ORDER)
    estimate = preflight["budget_estimates"]["selected_plan"]
    if estimate.get("models") != expected_plan:
        raise RuntimeError(
            f"Prepared budget selected {estimate.get('models')}, not {expected_plan}"
        )
    if not estimate.get("seconds_gate_pass") or not estimate.get("ru_gate_pass"):
        raise RuntimeError("Prepared campaign did not pass its 20% resource reserve")
    if circuit_manifest.get("total_compiled_pubs") != COMPILED_MODEL_COUNT * PUBS_PER_MODEL:
        raise RuntimeError("Circuit manifest has an unexpected compiled PUB count")
    if (
        circuit_manifest.get("pubs_per_model") != PUBS_PER_MODEL
        or circuit_manifest.get("shots_per_pub") != SHOTS_PER_PUB
        or model_manifest.get("dataset_id") != "QNIM_Q1_6_DATASET_V2_PCA64"
    ):
        raise RuntimeError("Prepared circuit protocol or dataset differs from authorization")

    _, y_validation, _, dataset_manifest, _ = _load_dataset_and_models()
    if dataset_manifest.get("dataset_id") != model_manifest["dataset_id"]:
        raise RuntimeError("Live validation dataset differs from the frozen model manifest")
    selection = model_manifest["validation_selection"]
    rows = [int(row) for row in selection["rows"]]
    labels = y_validation[rows]
    if (
        len(rows) != N_EXAMPLES
        or len(set(rows)) != N_EXAMPLES
        or not np.array_equal(
            np.bincount(labels, minlength=13),
            np.full(13, 20),
        )
    ):
        raise RuntimeError("Frozen 260-example validation selection is invalid")
    if model_manifest["dataset_manifest_sha256"] != integrity["source_hashes"]["dataset_manifest_sha256"]:
        raise RuntimeError("Dataset manifest hash differs between campaign artifacts")

    files = integrity["files_sha256"]
    models = {model["model_id"]: model for model in model_manifest["models"]}
    circuit_models = {
        model["model_id"]: model for model in circuit_manifest["models"]
    }
    if not set(MODEL_ORDER).issubset(models):
        raise RuntimeError("One or more selected architectures are missing from the manifest")
    if (
        circuit_manifest.get("backend") != BACKEND_NAME
        or circuit_manifest.get("instance") != INSTANCE_NAME
        or circuit_manifest.get("sampler_initialized") is not False
        or circuit_manifest.get("jobs_submitted") is not False
    ):
        raise RuntimeError("Compiled circuit manifest backend or submission state is invalid")
    for model_id in MODEL_ORDER:
        model = models[model_id]
        circuit_model = circuit_models[model_id]
        if (
            model["qubits"] != int(model_id[1:].split("_")[0])
            or model["seed"] != 42
            or model["spsa_steps"] != 50
            or model["physical_layout"] != circuit_model["layout"]
            or circuit_model["n_qubits"] != model["qubits"]
            or model["checkpoint_sha256"]
            != files.get(f"checkpoints/{model_id}/model_state.npz")
            or model["checkpoint_manifest_sha256"]
            != files.get(f"checkpoints/{model_id}/checkpoint_manifest.json")
        ):
            raise RuntimeError(f"{model_id} checkpoint or layout differs from preparation")
        checkpoint = _load_json(CAMPAIGN_DIR / "checkpoints" / model_id / "checkpoint_manifest.json")
        if (
            checkpoint.get("checkpoint_sha256") != model["checkpoint_sha256"]
            or checkpoint.get("component_sha256") != model["component_sha256"]
            or checkpoint.get("ibm_jobs_submitted") is not False
        ):
            raise RuntimeError(f"{model_id} checkpoint manifest is inconsistent")
        pubs = model.get("compiled_pubs", [])
        if len(pubs) != PUBS_PER_MODEL:
            raise RuntimeError(f"{model_id} does not contain exactly 780 compiled PUBs")
        expected_pairs = [(row, basis) for row in rows for basis in ("Z", "X", "Y")]
        actual_pairs = [
            (int(pub["validation_row"]), pub["basis"])
            for pub in sorted(pubs, key=lambda item: int(item["pub_index"]))
        ]
        if actual_pairs != expected_pairs:
            raise RuntimeError(f"{model_id} PUBs differ from the frozen row/basis order")
        for pub in pubs:
            relative = pub["qpy_file"].replace("\\", "/")
            if (
                pub["model_id"] != model_id
                or pub["shots"] != SHOTS_PER_PUB
                or pub["checkpoint_sha256"] != model["checkpoint_sha256"]
                or files.get(relative) != pub["qpy_sha256"]
            ):
                raise RuntimeError(f"{model_id} contains an unverified QPY PUB")
            if int(pub["class_id"]) != int(y_validation[int(pub["validation_row"])]):
                raise RuntimeError(f"{model_id} PUB label differs from validation data")

    previous_audit = model_manifest["historical_physical_point_audit"]
    if (
        previous_audit["Q8_50"]["job_id"] != "dc4v75lhdvas73bqe010"
        or previous_audit["Q12_50"]["job_id"] != "dc4v7l6q4uuc73a9hrgg"
        or previous_audit["Q8_50"]["pubs_verified"] != PUBS_PER_MODEL
        or previous_audit["Q12_50"]["pubs_verified"] != PUBS_PER_MODEL
    ):
        raise RuntimeError("Historical Q8/Q12 points failed the reuse audit")
    return model_manifest, integrity, preflight, y_validation, {
        "rows": rows,
        "models": models,
        "resource_usage": resource_usage,
        "resume_run_dir": resume_run_dir,
        "estimated_seconds_per_model": {
            model_id: float(
                preflight["budget_estimates"]["per_model"][model_id][
                    "conservative_estimate_seconds"
                ]
            )
            for model_id in MODEL_ORDER
        },
    }


def _read_model_circuits(
    model: dict[str, Any],
    y_validation: np.ndarray,
    backend: Any,
) -> list[Any]:
    model_id = model["model_id"]
    n_qubits = int(model["qubits"])
    expected_layout = model["physical_layout"]
    if len(expected_layout) != n_qubits:
        raise RuntimeError(f"{model_id} has an invalid physical layout")
    _check_calibration(
        {"physical_layout": expected_layout},
        *_calibration_maps(backend),
    )
    target = backend.target
    ordered_pubs = sorted(model["compiled_pubs"], key=lambda item: int(item["pub_index"]))
    circuits = []
    for index, pub in enumerate(ordered_pubs):
        if (
            int(pub["pub_index"]) != index
            or pub["logical_to_physical"] != expected_layout
            or pub["n_logical_qubits"] != n_qubits
            or pub["n_classical_bits"] != n_qubits
            or pub["shots"] != SHOTS_PER_PUB
            or pub["final_layout_preserved"] is not True
        ):
            raise RuntimeError(f"{model_id} PUB {index} changed its frozen layout or size")
        expected_map = [
            {
                "logical_qubit": qubit,
                "physical_qubit": expected_layout[qubit],
                "classical_bit": qubit,
            }
            for qubit in range(n_qubits)
        ]
        if pub["measurement_map"] != expected_map:
            raise RuntimeError(f"{model_id} PUB {index} has a changed measurement map")
        path = _relative_path(CAMPAIGN_DIR, pub["qpy_file"])
        if _sha256(path) != pub["qpy_sha256"]:
            raise RuntimeError(f"{model_id} PUB {index} QPY hash mismatch")
        with path.open("rb") as stream:
            restored = qpy.load(stream)
        if len(restored) != 1:
            raise RuntimeError(f"{model_id} PUB {index} QPY has an invalid circuit count")
        circuit = restored[0]
        if (
            circuit.num_parameters != 0
            or circuit.num_clbits != n_qubits
            or circuit.count_ops().get("measure", 0) != n_qubits
            or int(pub["class_id"]) != int(y_validation[int(pub["validation_row"])])
        ):
            raise RuntimeError(f"{model_id} PUB {index} is not a bound labelled measurement")
        for instruction in circuit.data:
            operation = instruction.operation
            if operation.name == "barrier":
                continue
            qargs = tuple(circuit.find_bit(bit).index for bit in instruction.qubits)
            if not target.instruction_supported(operation.name, qargs):
                raise RuntimeError(
                    f"{model_id} PUB {index} is incompatible with current Target "
                    f"at {operation.name}{qargs}"
                )
        circuits.append(circuit)
    if len(circuits) != PUBS_PER_MODEL:
        raise RuntimeError(f"{model_id} loaded {len(circuits)} circuits, not 780")
    return circuits


def _validate_loaded_circuits(
    model: dict[str, Any], circuits: list[Any], backend: Any
) -> None:
    target = backend.target
    for index, circuit in enumerate(circuits):
        for instruction in circuit.data:
            operation = instruction.operation
            if operation.name == "barrier":
                continue
            qargs = tuple(circuit.find_bit(bit).index for bit in instruction.qubits)
            if not target.instruction_supported(operation.name, qargs):
                raise RuntimeError(
                    f"{model['model_id']} PUB {index} is incompatible with current "
                    f"Target at {operation.name}{qargs}"
                )


def _quota(service: Any) -> dict[str, Any]:
    usage = service.usage()
    limit_ru = usage.get("usage_limit_ru")
    consumed_ru = usage.get("usage_consumed_ru")
    remaining_seconds = usage.get("usage_remaining_seconds")
    if limit_ru is None or consumed_ru is None or remaining_seconds is None:
        raise RuntimeError("Live Runtime quota does not provide seconds and RU")
    if usage.get("usage_limit_reached") is True:
        raise RuntimeError("IBM Runtime reports the account quota limit reached")
    return {
        "usage_period": usage.get("usage_period"),
        "usage_limit_ru": float(limit_ru),
        "usage_consumed_ru": float(consumed_ru),
        "usage_remaining_ru": float(limit_ru) - float(consumed_ru),
        "usage_remaining_seconds": float(remaining_seconds),
        "usage_consumed_seconds": usage.get("usage_consumed_seconds"),
        "usage_limit_reached": usage.get("usage_limit_reached"),
    }


def _live_gate(
    service: Any,
    model: dict[str, Any],
    remaining_models: tuple[str, ...],
    estimates: dict[str, float],
    initial_quota: dict[str, Any] | None,
    spent_seconds: float,
    spent_ru: float,
) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    backend = service.backend(BACKEND_NAME)
    status = backend.status()
    if not status.operational:
        raise RuntimeError(f"{BACKEND_NAME} is not operational")
    pending = service.jobs(
        limit=None,
        backend_name=BACKEND_NAME,
        pending=True,
        descending=True,
    )
    if pending:
        raise RuntimeError("Pending jobs exist in the active instance; refusing submission")
    quota = _quota(service)
    if initial_quota is None:
        initial_quota = quota
    remaining_seconds = sum(estimates[model_id] for model_id in remaining_models)
    remaining_ru = remaining_seconds / 60.0
    effective_seconds = min(
        quota["usage_remaining_seconds"],
        initial_quota["usage_remaining_seconds"] - spent_seconds,
    )
    effective_ru = min(
        quota["usage_remaining_ru"],
        initial_quota["usage_remaining_ru"] - spent_ru,
    )
    seconds_cap = 0.8 * effective_seconds
    ru_cap = 0.8 * effective_ru
    budget = {
        "remaining_models": list(remaining_models),
        "estimated_remaining_seconds": remaining_seconds,
        "estimated_remaining_ru_at_1_ru_per_minute": remaining_ru,
        "effective_available_seconds": effective_seconds,
        "effective_available_ru": effective_ru,
        "seconds_cap_after_20_percent_reserve": seconds_cap,
        "ru_cap_after_20_percent_reserve": ru_cap,
        "seconds_gate_pass": remaining_seconds <= seconds_cap,
        "ru_gate_pass": remaining_ru <= ru_cap,
    }
    if not budget["seconds_gate_pass"] or not budget["ru_gate_pass"]:
        raise RuntimeError("Remaining jobs would violate the mandatory 20% resource reserve")
    qubits, cz = _calibration_maps(backend)
    _check_calibration({"physical_layout": model["physical_layout"]}, qubits, cz)
    gate = {
        "backend_operational": bool(status.operational),
        "backend_pending_global": int(status.pending_jobs or 0),
        "active_instance_pending_for_backend": len(pending),
        "calibration_compatible": True,
        "selected_layout": model["physical_layout"],
        "usage_period": quota.get("usage_period"),
    }
    return backend, quota, budget, gate


def _new_run_directory() -> tuple[str, Path]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = CAMPAIGN_DIR / "executions" / run_id
    lock_path = CAMPAIGN_DIR / "execution_campaign.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(json.dumps({"run_id": run_id}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "raw_counts").mkdir()
    (run_dir / "calibration").mkdir()
    with (run_dir / "SUBMISSION_LEDGER.jsonl").open("x", encoding="utf-8"):
        pass
    return run_id, run_dir


def _submit_one_model(
    service: Any,
    model: dict[str, Any],
    circuits: list[Any],
    y_validation: np.ndarray,
    rows: list[int],
    remaining_models: tuple[str, ...],
    estimates: dict[str, float],
    initial_quota: dict[str, Any],
    spent_seconds: float,
    spent_ru: float,
    run_dir: Path,
) -> tuple[dict[str, Any], float, float]:
    model_id = model["model_id"]
    backend, quota_before, budget, gate = _live_gate(
        service,
        model,
        remaining_models,
        estimates,
        initial_quota,
        spent_seconds,
        spent_ru,
    )
    _validate_loaded_circuits(model, circuits, backend)
    calibration = _current_target_snapshot(backend)
    calibration.update(
        {
            "instance_alias": INSTANCE_NAME,
            "model_id": model_id,
            "layout": model["physical_layout"],
            "sampler_initialized": False,
            "jobs_submitted": model_id != MODEL_ORDER[0],
        }
    )
    _write_json_new(
        run_dir / "calibration" / f"{model_id}_CALIBRATION.json",
        calibration,
    )
    ledger = run_dir / "SUBMISSION_LEDGER.jsonl"
    _append_ledger(
        ledger,
        {
            "event": "SUBMISSION_INTENT",
            "model_id": model_id,
            "backend": BACKEND_NAME,
            "instance": INSTANCE_NAME,
            "pubs": len(circuits),
            "shots_per_pub": SHOTS_PER_PUB,
            "total_shots": len(circuits) * SHOTS_PER_PUB,
            "checkpoint_sha256": model["checkpoint_sha256"],
            "qpy_sha256": [pub["qpy_sha256"] for pub in model["compiled_pubs"]],
            "quota_before": quota_before,
            "budget_gate": budget,
            "runtime_gate": gate,
            "sampler_run_called": False,
            "retry_permitted": False,
        },
    )

    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    _append_ledger(
        ledger,
        {
            "event": "SAMPLER_INITIALIZED",
            "model_id": model_id,
            "sampler_initialized": True,
            "sampler_run_called": False,
        },
    )
    try:
        job = sampler.run(circuits, shots=SHOTS_PER_PUB)
    except Exception as exc:
        _append_ledger(
            ledger,
            {
                "event": "SUBMISSION_UNKNOWN",
                "model_id": model_id,
                "error_type": type(exc).__name__,
                "sampler_run_called": True,
                "retry_permitted": False,
            },
        )
        raise RuntimeError(
            f"{model_id} submission is ambiguous; reconcile before another submission"
        ) from None
    job_id = str(job.job_id())
    if not job_id:
        _append_ledger(
            ledger,
            {
                "event": "JOB_ID_UNAVAILABLE",
                "model_id": model_id,
                "sampler_run_called": True,
                "retry_permitted": False,
            },
        )
        raise RuntimeError(f"{model_id} was submitted but Runtime returned no Job ID")
    _append_ledger(
        ledger,
        {
            "event": "JOB_ACCEPTED",
            "model_id": model_id,
            "job_id": job_id,
            "sampler_run_called": True,
            "retry_permitted": False,
        },
    )
    print(f"{model_id}: accepted Job ID {job_id}; waiting for completion", flush=True)

    try:
        result = job.result()
    except Exception as exc:
        _append_ledger(
            ledger,
            {
                "event": "RESULT_COLLECTION_FAILED",
                "model_id": model_id,
                "job_id": job_id,
                "error_type": type(exc).__name__,
                "retry_permitted": False,
            },
        )
        raise RuntimeError(f"{model_id} result unavailable; do not resubmit") from exc
    final_status = str(job.status())
    if final_status not in ("JobStatus.DONE", "DONE") or len(result) != PUBS_PER_MODEL:
        _append_ledger(
            ledger,
            {
                "event": "RESULT_VALIDATION_FAILED",
                "model_id": model_id,
                "job_id": job_id,
                "final_status": final_status,
                "pubs_received": len(result),
                "pubs_expected": PUBS_PER_MODEL,
                "retry_permitted": False,
            },
        )
        raise RuntimeError(f"{model_id} job result failed status/PUB validation")
    ordered_pubs = sorted(model["compiled_pubs"], key=lambda item: int(item["pub_index"]))
    records = []
    for pub_index, (pub_result, pub_meta) in enumerate(zip(result, ordered_pubs)):
        counts = _extract_runtime_counts(
            pub_result,
            expected_shots=SHOTS_PER_PUB,
            logical_qubits=int(model["qubits"]),
            pub_index=pub_index,
        )
        row = int(pub_meta["validation_row"])
        if row not in rows or int(pub_meta["class_id"]) != int(y_validation[row]):
            raise RuntimeError(f"{model_id} PUB {pub_index} label/row mismatch")
        records.append(
            {
                "job_id": job_id,
                "model_id": model_id,
                "pub_index": pub_index,
                "validation_row": row,
                "example_id": f"val_{row:04d}",
                "true_label": int(y_validation[row]),
                "class_id": int(pub_meta["class_id"]),
                "basis": pub_meta["basis"],
                "shots_requested": SHOTS_PER_PUB,
                "shots_observed": sum(counts.values()),
                "counts": counts,
                "qpy_sha256": pub_meta["qpy_sha256"],
            }
        )
    if len(records) != PUBS_PER_MODEL or any(
        item["shots_observed"] != SHOTS_PER_PUB for item in records
    ):
        raise RuntimeError(f"{model_id} raw counts failed shot/PUB validation")
    count_path = run_dir / "raw_counts" / f"{model_id}_RAW_COUNTS.jsonl"
    with count_path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    try:
        job_usage = float(job.usage())
        job_usage_error = None
    except Exception as exc:
        job_usage = None
        job_usage_error = type(exc).__name__
    try:
        job_usage_ru = job.usage(resource_units=True)
        job_usage_ru_status = "available"
    except TypeError as exc:
        job_usage_ru = None
        job_usage_ru_status = f"unsupported: {type(exc).__name__}"
    try:
        metrics = job.metrics()
        metrics_usage = metrics.get("usage")
        metrics_error = None
    except Exception as exc:
        metrics_usage = None
        metrics_error = f"{type(exc).__name__}: {exc}"
    quota_after = _quota(service)
    account_seconds_delta = (
        None
        if quota_after["usage_consumed_seconds"] is None
        or quota_before["usage_consumed_seconds"] is None
        else float(quota_after["usage_consumed_seconds"])
        - float(quota_before["usage_consumed_seconds"])
    )
    account_ru_delta = (
        quota_after["usage_consumed_ru"] - quota_before["usage_consumed_ru"]
    )
    metric_seconds = (
        float(metrics_usage["quantum_seconds"])
        if isinstance(metrics_usage, dict)
        and metrics_usage.get("quantum_seconds") is not None
        else None
    )
    positive_seconds = [
        value
        for value in (job_usage, metric_seconds, account_seconds_delta)
        if value is not None and value > 0
    ]
    actual_seconds = max(positive_seconds) if positive_seconds else None
    actual_ru_for_gate = max(
        [account_ru_delta, actual_seconds / 60.0 if actual_seconds else 0.0]
        + ([float(job_usage_ru)] if isinstance(job_usage_ru, (int, float)) else [])
    )
    record = {
        "model_id": model_id,
        "job_id": job_id,
        "final_status": final_status,
        "pubs_expected": PUBS_PER_MODEL,
        "pubs_received": len(records),
        "shots_per_pub": SHOTS_PER_PUB,
        "shots_received_total": sum(item["shots_observed"] for item in records),
        "raw_counts_file": str(count_path.relative_to(run_dir)).replace("\\", "/"),
        "raw_counts_sha256": _sha256(count_path),
        "job_usage_seconds": job_usage,
        "job_usage_error": job_usage_error,
        "job_usage_resource_units": job_usage_ru,
        "job_usage_resource_units_status": job_usage_ru_status,
        "job_metrics_usage": metrics_usage,
        "job_metrics_error": metrics_error,
        "account_ru_delta_during_job": account_ru_delta,
        "account_seconds_delta_during_job": account_seconds_delta,
        "reported_actual_seconds_for_budget": actual_seconds,
        "conservative_ru_for_budget": actual_ru_for_gate,
        "quota_after": quota_after,
    }
    _write_json_new(run_dir / f"{model_id}_JOB_RECORD.json", record)
    _append_ledger(ledger, {"event": "JOB_RESULTS_VALIDATED", **record})
    if actual_seconds is None:
        raise RuntimeError(
            f"{model_id} counts saved but actual Runtime usage is unavailable; stop campaign"
        )
    print(
        f"{model_id}: DONE {job_id}; verified 780x128; "
        f"actual={actual_seconds:.3f}s, RU delta={account_ru_delta:.6f}",
        flush=True,
    )
    return record, actual_seconds, actual_ru_for_gate


def run_campaign(execute: bool) -> Path | None:
    _, _, _, y_validation, data = _verify_prepared_campaign()
    models = data["models"]
    rows = data["rows"]
    estimates = data["estimated_seconds_per_model"]
    circuits_by_model: dict[str, list[Any]] = {}
    service = _connect_runtime()
    backend = service.backend(BACKEND_NAME)
    status = backend.status()
    if not status.operational:
        raise RuntimeError(f"{BACKEND_NAME} is not operational")
    pending = service.jobs(
        limit=None,
        backend_name=BACKEND_NAME,
        pending=True,
        descending=True,
    )
    if pending:
        raise RuntimeError("Pending jobs exist in the active instance; refusing submission")
    qubits, cz = _calibration_maps(backend)
    for model_id in MODEL_ORDER:
        model = models[model_id]
        _check_calibration({"physical_layout": model["physical_layout"]}, qubits, cz)
        circuits_by_model[model_id] = _read_model_circuits(
            model, y_validation, backend
        )
    initial_quota = _quota(service)
    initial_budget_seconds = sum(estimates.values())
    initial_budget_ru = initial_budget_seconds / 60.0
    seconds_cap = 0.8 * initial_quota["usage_remaining_seconds"]
    ru_cap = 0.8 * initial_quota["usage_remaining_ru"]
    if initial_budget_seconds > seconds_cap or initial_budget_ru > ru_cap:
        raise RuntimeError(
            "Fresh quota no longer supports the selected models with the required "
            "20% reserve"
        )
    first_gate = {
        "estimated_seconds": initial_budget_seconds,
        "estimated_ru_at_1_ru_per_minute": initial_budget_ru,
        "seconds_cap_after_20_percent_reserve": seconds_cap,
        "ru_cap_after_20_percent_reserve": ru_cap,
        "seconds_gate_pass": True,
        "ru_gate_pass": True,
    }
    per_model_preflight = []
    for index, model_id in enumerate(MODEL_ORDER):
        _, quota, budget, gate = _live_gate(
            service,
            models[model_id],
            MODEL_ORDER[index:],
            estimates,
            initial_quota,
            0.0,
            0.0,
        )
        per_model_preflight.append(
            {
                "model_id": model_id,
                "quota": quota,
                "budget_gate": budget,
                "runtime_gate": gate,
            }
        )
    print(
        "Fresh preflight PASS: "
        f"seconds={initial_quota['usage_remaining_seconds']:.3f}, "
        f"RU={initial_quota['usage_remaining_ru']:.6f}, "
        f"account pending=0, global backend pending={int(status.pending_jobs or 0)}; "
        f"selected={list(MODEL_ORDER)}, estimate={initial_budget_seconds:.3f}s/"
        f"{initial_budget_ru:.6f}RU",
        flush=True,
    )
    if not execute:
        if data["resume_run_dir"] is not None:
            print("Check-only complete; reconciled a pre-submit run with no Sampler/job call.")
        else:
            print("Check-only complete; no execution lock, Sampler, or jobs created.")
        return None

    resume_run_dir = data["resume_run_dir"]
    if resume_run_dir is None:
        run_id, run_dir = _new_run_directory()
    else:
        run_dir = resume_run_dir
        run_id = run_dir.name
    snapshot = _current_target_snapshot(backend)
    snapshot.update(
        {
            "instance_alias": INSTANCE_NAME,
            "sampler_initialized": False,
            "jobs_submitted": False,
        }
    )
    _write_json_new(
        run_dir
        / (
            "EXECUTION_PREFLIGHT_RESUME_01.json"
            if resume_run_dir is not None
            else "EXECUTION_PREFLIGHT.json"
        ),
        {
            "run_id": run_id,
            "backend": BACKEND_NAME,
            "instance": INSTANCE_NAME,
            "models": list(MODEL_ORDER),
            "pubs_per_model": PUBS_PER_MODEL,
            "shots_per_pub": SHOTS_PER_PUB,
            "total_shots": len(MODEL_ORDER) * PUBS_PER_MODEL * SHOTS_PER_PUB,
            "initial_quota": initial_quota,
            "budget_gate": first_gate,
            "per_model_preflight_gates": per_model_preflight,
            "backend_operational": bool(status.operational),
            "global_backend_pending_jobs": int(status.pending_jobs or 0),
            "active_instance_pending_jobs": 0,
            "calibration_snapshot": snapshot,
            "preparation_integrity_sha256": _sha256(
                CAMPAIGN_DIR / "QNIM_SCALING_INTEGRITY.json"
            ),
            "sampler_initialized": False,
            "jobs_submitted": False,
            "test_accessed": False,
        },
    )
    ledger = run_dir / "SUBMISSION_LEDGER.jsonl"
    if resume_run_dir is not None:
        _append_ledger(
            ledger,
            {
                "event": "EXECUTION_RESUMED",
                "run_id": run_id,
                "previous_ledger_reconciled": "CAMPAIGN_STARTED only; no Sampler or job call",
                "sampler_initialized": False,
                "retry_permitted": False,
            },
        )
    else:
        _append_ledger(
            ledger,
            {
                "event": "CAMPAIGN_STARTED",
                "run_id": run_id,
                "models": list(MODEL_ORDER),
                "max_jobs": len(MODEL_ORDER),
                "max_pubs": len(MODEL_ORDER) * PUBS_PER_MODEL,
                "max_shots": len(MODEL_ORDER) * PUBS_PER_MODEL * SHOTS_PER_PUB,
                "retry_permitted": False,
            },
        )
    records = []
    spent_seconds = 0.0
    spent_ru = 0.0
    for index, model_id in enumerate(MODEL_ORDER):
        remaining = MODEL_ORDER[index:]
        record, job_seconds, job_ru = _submit_one_model(
            service,
            models[model_id],
            circuits_by_model[model_id],
            y_validation,
            rows,
            remaining,
            estimates,
            initial_quota,
            spent_seconds,
            spent_ru,
            run_dir,
        )
        records.append(record)
        spent_seconds += job_seconds
        spent_ru += job_ru
        next_models = MODEL_ORDER[index + 1 :]
        if next_models:
            _, quota_after, budget_after, gate_after = _live_gate(
                service,
                models[next_models[0]],
                next_models,
                estimates,
                initial_quota,
                spent_seconds,
                spent_ru,
            )
            _append_ledger(
                ledger,
                {
                    "event": "REMAINING_RESOURCE_GATE_PASSED",
                    "after_model": model_id,
                    "quota_after": quota_after,
                    "budget_gate": budget_after,
                    "runtime_gate": gate_after,
                },
            )
    _write_json_new(
        run_dir / "CAMPAIGN_JOBS.json",
        {
            "run_id": run_id,
            "jobs": records,
            "job_count": len(records),
            "total_pubs": sum(record["pubs_received"] for record in records),
            "total_shots": sum(record["shots_received_total"] for record in records),
            "reported_actual_seconds_for_budget": spent_seconds,
            "conservative_ru_for_budget": spent_ru,
            "jobs_submitted": True,
            "sampler_run_calls": len(records),
            "test_accessed": False,
        },
    )
    _append_ledger(
        ledger,
        {
            "event": "CAMPAIGN_JOBS_COMPLETE",
            "run_id": run_id,
            "job_count": len(records),
            "total_pubs": sum(record["pubs_received"] for record in records),
            "total_shots": sum(record["shots_received_total"] for record in records),
        },
    )
    print(f"Campaign jobs complete; ledger and raw counts: {run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Verify without submitting")
    mode.add_argument("--execute", action="store_true", help="Execute the authorized jobs")
    args = parser.parse_args()
    run_campaign(execute=args.execute)


if __name__ == "__main__":
    main()
