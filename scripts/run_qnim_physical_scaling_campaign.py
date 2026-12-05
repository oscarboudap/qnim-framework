"""Submit the preflighted Q8/Q12/Q16 campaign exactly once, with resource gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import qpy
from qiskit_ibm_runtime import QiskitRuntimeService

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_qnim_physical_scaling import (
    BACKEND_NAME,
    INSTANCE_NAME,
    OUTPUT_DIR as PREFLIGHT_DIR,
    _check_calibration,
    _calibration_maps,
    _current_target_snapshot,
    _load_dataset_and_models,
    _select_validation_rows,
)
from src.ibm_credentials import get_ibm_quantum_token
from src.infrastructure.qiskit_vqc_trainer import _extract_runtime_counts

MODEL_ORDER = ("Q8_50", "Q12_50", "Q16_50")
SHOTS_PER_PUB = 128
PUBS_PER_MODEL = 780
TOTAL_SHOTS = len(MODEL_ORDER) * PUBS_PER_MODEL * SHOTS_PER_PUB
EXECUTIONS_DIR = PREFLIGHT_DIR / "executions"
LOCK_PATH = PREFLIGHT_DIR / "execution_campaign.lock"


def _sha256_file(path: Path) -> str:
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
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(
                row,
                sort_keys=True,
                allow_nan=False,
                default=_json_default,
            )
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative_path(root: Path, relative: str) -> Path:
    return root / relative.replace("\\", os.sep).replace("/", os.sep)


def _verify_preflight_files(
    manifest: dict[str, Any],
    integrity: dict[str, Any],
) -> None:
    if integrity.get("circuit_count") != 2340:
        raise RuntimeError("Preflight integrity does not describe 2,340 circuits")
    if len(integrity.get("qpy_sha256", {})) != 2340:
        raise RuntimeError("Preflight integrity is missing QPY hashes")
    if manifest.get("campaign_totals", {}).get("total_pubs") != 2340:
        raise RuntimeError("Circuit manifest has an unexpected PUB total")
    if manifest.get("campaign_totals", {}).get("total_shots") != TOTAL_SHOTS:
        raise RuntimeError("Circuit manifest has an unexpected shot total")
    if manifest.get("submission") != {
        "sampler_initialized": False,
        "sampler_run_called": False,
        "jobs_submitted": False,
        "explicit_execution_authorization_received": False,
    }:
        raise RuntimeError("Preflight submission state is not pristine")
    if integrity.get("jobs_submitted") or integrity.get("test_accessed"):
        raise RuntimeError("Preflight integrity reports prior jobs or TEST access")

    for relative, expected in integrity["artifact_sha256"].items():
        path = _relative_path(PREFLIGHT_DIR, relative)
        if not path.is_file() or _sha256_file(path) != expected:
            raise RuntimeError(f"Prepared artifact hash mismatch: {relative}")
    for relative, expected in integrity["qpy_sha256"].items():
        path = _relative_path(PREFLIGHT_DIR, relative)
        if not path.is_file() or _sha256_file(path) != expected:
            raise RuntimeError(f"Prepared QPY hash mismatch: {relative}")

    models = manifest.get("models", [])
    if [model.get("model_id") for model in models] != list(MODEL_ORDER):
        raise RuntimeError("The frozen model order differs from the authorization")
    for model in models:
        pubs = model.get("pubs", [])
        if len(pubs) != PUBS_PER_MODEL:
            raise RuntimeError(f"{model['model_id']} does not have 780 PUBs")
        if any(pub.get("shots") != SHOTS_PER_PUB for pub in pubs):
            raise RuntimeError(f"{model['model_id']} has a non-128-shot PUB")
        if any(pub.get("model_id") != model["model_id"] for pub in pubs):
            raise RuntimeError(f"{model['model_id']} contains a mismatched PUB")


def _load_and_verify_models(
    manifest: dict[str, Any],
    integrity: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, Any]]]:
    X_validation, y_validation, models, _, _ = _load_dataset_and_models()
    rows = _select_validation_rows(y_validation)
    if rows != manifest["validation_selection"]["rows"]:
        raise RuntimeError("Frozen validation row selection changed")
    if manifest["validation_selection"]["class_counts"] != [20] * 13:
        raise RuntimeError("Frozen validation selection is not 20 examples per class")

    loaded = {model["model_id"]: model for model in models}
    if tuple(loaded) != MODEL_ORDER:
        raise RuntimeError("The verified frozen checkpoints do not match Q8/Q12/Q16")
    for model_meta in manifest["models"]:
        model_id = model_meta["model_id"]
        model = loaded[model_id]
        if model["state_sha256"] != model_meta["checkpoint_sha256"]:
            raise RuntimeError(f"{model_id} checkpoint hash differs from its manifest")
        if (
            integrity["model_checkpoint_sha256"].get(model_id)
            != model["state_sha256"]
        ):
            raise RuntimeError(f"{model_id} checkpoint hash differs from integrity file")
        if model["component_sha256"] != model_meta["component_sha256"]:
            raise RuntimeError(f"{model_id} component hashes differ from its manifest")
        if (
            integrity["model_component_sha256"].get(model_id)
            != model["component_sha256"]
        ):
            raise RuntimeError(f"{model_id} component hashes differ from integrity file")
    return X_validation, y_validation, loaded


def _quota(service: QiskitRuntimeService) -> dict[str, Any]:
    usage = service.usage()
    limit_ru = usage.get("usage_limit_ru")
    consumed_ru = usage.get("usage_consumed_ru")
    remaining_ru = (
        None
        if limit_ru is None or consumed_ru is None
        else float(limit_ru) - float(consumed_ru)
    )
    remaining_seconds = usage.get("usage_remaining_seconds")
    if (
        remaining_ru is None
        or remaining_seconds is None
        or usage.get("usage_limit_reached") is True
    ):
        raise RuntimeError("Live Runtime quota does not provide both resource limits")
    return {
        "usage_period": usage.get("usage_period"),
        "usage_limit_ru": float(limit_ru),
        "usage_consumed_ru": float(consumed_ru),
        "usage_remaining_ru": remaining_ru,
        "usage_remaining_seconds": float(remaining_seconds),
        "usage_consumed_seconds": usage.get("usage_consumed_seconds"),
        "usage_limit_reached": usage.get("usage_limit_reached"),
    }


def _check_budget(
    quota: dict[str, Any],
    remaining_models: tuple[str, ...],
    seconds_per_model: dict[str, float],
    conservative_seconds_used: float,
    initial_quota: dict[str, Any],
) -> dict[str, Any]:
    estimated_remaining_seconds = sum(
        seconds_per_model[model_id] for model_id in remaining_models
    )
    estimated_remaining_ru = estimated_remaining_seconds / 60.0
    effective_seconds = min(
        quota["usage_remaining_seconds"],
        initial_quota["usage_remaining_seconds"] - conservative_seconds_used,
    )
    effective_ru = min(
        quota["usage_remaining_ru"],
        initial_quota["usage_remaining_ru"] - conservative_seconds_used / 60.0,
    )
    seconds_cap = 0.75 * effective_seconds
    ru_cap = 0.75 * effective_ru
    result = {
        "remaining_models": list(remaining_models),
        "estimated_remaining_seconds": estimated_remaining_seconds,
        "estimated_remaining_ru_at_1_ru_per_minute": estimated_remaining_ru,
        "effective_available_seconds": effective_seconds,
        "effective_available_ru": effective_ru,
        "seconds_cap_after_25_percent_reserve": seconds_cap,
        "ru_cap_after_25_percent_reserve": ru_cap,
        "seconds_gate_pass": estimated_remaining_seconds <= seconds_cap,
        "ru_gate_pass": estimated_remaining_ru <= ru_cap,
    }
    if not result["seconds_gate_pass"] or not result["ru_gate_pass"]:
        raise RuntimeError(
            "The remaining campaign would violate the 25% resource reserve"
        )
    return result


def _read_model_circuits(
    model_meta: dict[str, Any],
    backend: Any,
) -> list[Any]:
    model_id = model_meta["model_id"]
    n_qubits = int(model_meta["n_qubits"])
    expected_layout = model_meta["physical_layout"]
    target = backend.target
    circuits = []
    for index, pub in enumerate(model_meta["pubs"]):
        if pub["logical_to_physical"] != expected_layout:
            raise RuntimeError(f"{model_id} PUB {index} changed its frozen layout")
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
        path = _relative_path(PREFLIGHT_DIR, pub["qpy_file"])
        if _sha256_file(path) != pub["qpy_sha256"]:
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
        ):
            raise RuntimeError(f"{model_id} PUB {index} is not a bound measured circuit")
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
    return circuits


def _runtime_gate(
    service: QiskitRuntimeService,
    model_meta: dict[str, Any],
    seconds_per_model: dict[str, float],
    remaining_models: tuple[str, ...],
    conservative_seconds_used: float,
    initial_quota: dict[str, Any],
) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    backend = service.backend(BACKEND_NAME)
    status = backend.status()
    if not status.operational:
        raise RuntimeError(f"{BACKEND_NAME} is not operational")
    pending = service.jobs(
        limit=None,
        backend_name=BACKEND_NAME,
        pending=True,
    )
    if pending:
        raise RuntimeError(
            "Pending jobs exist in the active instance; refusing to submit another job"
        )
    quota = _quota(service)
    budget = _check_budget(
        quota,
        remaining_models,
        seconds_per_model,
        conservative_seconds_used,
        initial_quota,
    )
    qubits, cz = _calibration_maps(backend)
    _check_calibration(model_meta, qubits, cz)
    return backend, quota, budget, {
        "backend_operational": bool(status.operational),
        "backend_pending_global": int(status.pending_jobs or 0),
        "active_instance_pending_for_backend": len(pending),
        "selected_layout": model_meta["physical_layout"],
        "calibration_compatible": True,
    }


def _create_run_directory() -> tuple[str, Path]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = EXECUTIONS_DIR / run_id
    EXECUTIONS_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {"run_id": run_id, "created_at_utc": datetime.now(timezone.utc).isoformat()},
                sort_keys=True,
            )
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    run_dir.mkdir(exist_ok=False)
    (run_dir / "raw_counts").mkdir()
    (run_dir / "calibration").mkdir()
    ledger = run_dir / "SUBMISSION_LEDGER.jsonl"
    with ledger.open("x", encoding="utf-8"):
        pass
    return run_id, run_dir


def _submit_one_model(
    service: QiskitRuntimeService,
    integrity: dict[str, Any],
    model_meta: dict[str, Any],
    y_validation: np.ndarray,
    seconds_per_model: dict[str, float],
    remaining_models: tuple[str, ...],
    conservative_seconds_used: float,
    initial_quota: dict[str, Any],
    run_dir: Path,
) -> tuple[float, dict[str, Any]]:
    model_id = model_meta["model_id"]
    ledger = run_dir / "SUBMISSION_LEDGER.jsonl"
    backend, quota_before, budget, gate = _runtime_gate(
        service,
        model_meta,
        seconds_per_model,
        remaining_models,
        conservative_seconds_used,
        initial_quota,
    )
    verified_models = {
        item["model_id"]: item for item in _load_dataset_and_models()[2]
    }
    fresh_model = verified_models[model_id]
    if (
        fresh_model["state_sha256"] != integrity["model_checkpoint_sha256"][model_id]
        or fresh_model["component_sha256"]
        != integrity["model_component_sha256"][model_id]
    ):
        raise RuntimeError(f"{model_id} checkpoint changed before submission")
    circuits = _read_model_circuits(model_meta, backend)
    if len(circuits) != PUBS_PER_MODEL:
        raise RuntimeError(f"{model_id} did not load exactly 780 frozen circuits")
    if any(
        int(pub["class_id"]) != int(y_validation[int(pub["validation_row"])])
        for pub in model_meta["pubs"]
    ):
        raise RuntimeError(f"{model_id} PUB labels no longer match fixed validation")
    snapshot = _current_target_snapshot(backend)
    snapshot["instance_alias"] = INSTANCE_NAME
    snapshot["model_id"] = model_id
    snapshot["sampler_initialized"] = model_id != MODEL_ORDER[0]
    snapshot["jobs_submitted"] = model_id != MODEL_ORDER[0]
    snapshot["jobs_submitted_before_snapshot"] = model_id != MODEL_ORDER[0]
    snapshot_path = run_dir / "calibration" / f"{model_id}_CALIBRATION.json"
    _write_json_new(snapshot_path, snapshot)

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
            "checkpoint_sha256": model_meta["checkpoint_sha256"],
            "qpy_sha256": [pub["qpy_sha256"] for pub in model_meta["pubs"]],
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
            f"{model_id} submission response is ambiguous; reconcile before any retry"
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
    print(f"{model_id}: accepted Job ID {job_id}; waiting for final result", flush=True)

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
        raise RuntimeError(
            f"{model_id} Job {job_id} has no verified result; do not resubmit"
        ) from exc
    final_status = str(job.status())
    if final_status not in ("JobStatus.DONE", "DONE"):
        _append_ledger(
            ledger,
            {
                "event": "RESULT_VALIDATION_FAILED",
                "model_id": model_id,
                "job_id": job_id,
                "final_status": final_status,
                "retry_permitted": False,
            },
        )
        raise RuntimeError(
            f"{model_id} Job {job_id} returned results in unexpected state "
            f"{final_status}; do not resubmit"
        )
    if len(result) != PUBS_PER_MODEL:
        _append_ledger(
            ledger,
            {
                "event": "RESULT_VALIDATION_FAILED",
                "model_id": model_id,
                "job_id": job_id,
                "pubs_received": len(result),
                "pubs_expected": PUBS_PER_MODEL,
                "retry_permitted": False,
            },
        )
        raise RuntimeError(
            f"{model_id} Job {job_id} returned {len(result)} PUBs; expected 780"
        )

    records = []
    try:
        for pub_index, (pub_result, pub_meta) in enumerate(
            zip(result, model_meta["pubs"])
        ):
            counts = _extract_runtime_counts(
                pub_result,
                expected_shots=SHOTS_PER_PUB,
                logical_qubits=int(model_meta["n_qubits"]),
                pub_index=pub_index,
            )
            row = int(pub_meta["validation_row"])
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
    except Exception as exc:
        _append_ledger(
            ledger,
            {
                "event": "RESULT_VALIDATION_FAILED",
                "model_id": model_id,
                "job_id": job_id,
                "error_type": type(exc).__name__,
                "retry_permitted": False,
            },
        )
        raise
    if len(records) != PUBS_PER_MODEL or any(
        record["shots_observed"] != SHOTS_PER_PUB for record in records
    ):
        raise RuntimeError(f"{model_id} raw counts failed shot/PUB validation")
    count_path = run_dir / "raw_counts" / f"{model_id}_RAW_COUNTS.jsonl"
    with count_path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(
                json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
            )
        stream.flush()
        os.fsync(stream.fileno())

    try:
        job_usage_seconds = float(job.usage())
        job_usage_error = None
    except Exception as exc:
        job_usage_seconds = None
        job_usage_error = type(exc).__name__
    try:
        job_usage_ru = job.usage(resource_units=True)
        job_usage_ru_status = "available"
    except TypeError:
        job_usage_ru = None
        job_usage_ru_status = "unsupported_by_installed_runtime"
    try:
        metrics = job.metrics()
        metrics_usage = metrics.get("usage")
        metrics_error = None
    except Exception as exc:
        metrics_usage = None
        metrics_error = type(exc).__name__
    quota_after = _quota(service)
    account_ru_delta = (
        quota_after["usage_consumed_ru"] - quota_before["usage_consumed_ru"]
    )
    account_seconds_delta = (
        None
        if quota_after["usage_consumed_seconds"] is None
        or quota_before["usage_consumed_seconds"] is None
        else quota_after["usage_consumed_seconds"]
        - quota_before["usage_consumed_seconds"]
    )
    record = {
        "model_id": model_id,
        "job_id": job_id,
        "final_status": final_status,
        "pubs_expected": PUBS_PER_MODEL,
        "pubs_received": len(records),
        "shots_per_pub": SHOTS_PER_PUB,
        "shots_received_total": sum(item["shots_observed"] for item in records),
        "raw_counts_file": str(count_path.relative_to(run_dir)),
        "raw_counts_sha256": _sha256_file(count_path),
        "job_usage_seconds": job_usage_seconds,
        "job_usage_error": job_usage_error,
        "job_usage_ru": job_usage_ru,
        "job_usage_ru_status": job_usage_ru_status,
        "job_metrics_usage": metrics_usage,
        "job_metrics_error": metrics_error,
        "account_ru_delta_during_job": account_ru_delta,
        "account_seconds_delta_during_job": account_seconds_delta,
        "quota_after": quota_after,
    }
    job_record_path = run_dir / f"{model_id}_JOB_RECORD.json"
    _write_json_new(job_record_path, record)
    _append_ledger(
        ledger,
        {
            "event": "JOB_RESULTS_VALIDATED",
            **record,
        },
    )
    if job_usage_seconds is None:
        raise RuntimeError(
            f"{model_id} counts are saved but real job usage is unavailable; stop campaign"
        )
    print(
        f"{model_id}: DONE {job_id}; 780 PUBs × 128 shots verified; "
        f"job usage={job_usage_seconds:.3f}s; account RU delta={account_ru_delta:.6f}",
        flush=True,
    )
    return job_usage_seconds, record


def _initial_preflight() -> tuple[
    QiskitRuntimeService,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    np.ndarray,
    dict[str, float],
    dict[str, Any],
]:
    manifest = _load_json(PREFLIGHT_DIR / "QNIM_PHYSICAL_SCALING_CIRCUIT_MANIFEST.json")
    integrity = _load_json(PREFLIGHT_DIR / "QNIM_PHYSICAL_SCALING_INTEGRITY.json")
    preflight = _load_json(PREFLIGHT_DIR / "QNIM_PHYSICAL_SCALING_PREFLIGHT.json")
    _verify_preflight_files(manifest, integrity)
    _, y_validation, _ = _load_and_verify_models(manifest, integrity)
    expected_seconds = preflight["cost_estimates"]["A_canary_empirical"][
        "scaled_usage_estimation_seconds_per_model"
    ]
    seconds_per_model = {
        model_id: float(expected_seconds[model_id]) for model_id in MODEL_ORDER
    }
    token = get_ibm_quantum_token()
    if not token:
        raise RuntimeError("IBM Runtime credential is unavailable")
    try:
        service = QiskitRuntimeService(
            channel="ibm_quantum_platform",
            token=token,
            instance=INSTANCE_NAME,
        )
    finally:
        del token
    backend = service.backend(BACKEND_NAME)
    status = backend.status()
    if not status.operational:
        raise RuntimeError(f"{BACKEND_NAME} is not operational")
    pending = service.jobs(
        limit=None,
        backend_name=BACKEND_NAME,
        pending=True,
    )
    if pending:
        raise RuntimeError(
            "Pending jobs exist in the active instance; refusing to submit another job"
        )
    quota = _quota(service)
    budget = _check_budget(
        quota,
        MODEL_ORDER,
        seconds_per_model,
        0.0,
        quota,
    )
    runtime_gate = {
        "backend_operational": bool(status.operational),
        "backend_pending_global": int(status.pending_jobs or 0),
        "active_instance_pending_for_backend": len(pending),
    }
    qubits, cz = _calibration_maps(backend)
    for model_meta in manifest["models"]:
        _check_calibration(model_meta, qubits, cz)
        _read_model_circuits(model_meta, backend)
    return (
        service,
        manifest,
        integrity,
        preflight,
        y_validation,
        seconds_per_model,
        {
            "quota": quota,
            "budget": budget,
            "runtime_gate": runtime_gate,
            "backend": backend,
            "calibration_snapshot": _current_target_snapshot(backend),
        },
    )


def execute_campaign(check_only: bool) -> Path | None:
    (
        service,
        manifest,
        integrity,
        preflight,
        y_validation,
        seconds_per_model,
        initial,
    ) = _initial_preflight()
    print(
        "Fresh preflight PASS: "
        f"seconds={initial['quota']['usage_remaining_seconds']:.3f}, "
        f"RU={initial['quota']['usage_remaining_ru']:.6f}, "
        f"pending jobs=0, backend operational; "
        f"estimated campaign={sum(seconds_per_model.values()):.3f}s/"
        f"{sum(seconds_per_model.values()) / 60.0:.6f}RU",
        flush=True,
    )
    if check_only:
        print("Check-only complete; no Sampler initialized and no jobs submitted.")
        return None

    run_id, run_dir = _create_run_directory()
    _write_json_new(
        run_dir / "EXECUTION_PREFLIGHT.json",
        {
            "run_id": run_id,
            "authorization": "explicit user authorization dated 2026-11-27",
            "backend": BACKEND_NAME,
            "instance": INSTANCE_NAME,
            "models": list(MODEL_ORDER),
            "pubs_per_model": PUBS_PER_MODEL,
            "shots_per_pub": SHOTS_PER_PUB,
            "total_shots": TOTAL_SHOTS,
            "quota": initial["quota"],
            "budget_gate": initial["budget"],
            "runtime_gate": initial["runtime_gate"],
            "estimated_seconds_per_model": seconds_per_model,
            "calibration_snapshot": initial["calibration_snapshot"],
            "preflight_integrity_sha256": _sha256_file(
                PREFLIGHT_DIR / "QNIM_PHYSICAL_SCALING_INTEGRITY.json"
            ),
            "sampler_initialized": False,
            "jobs_submitted": False,
            "test_accessed": False,
        },
    )
    ledger = run_dir / "SUBMISSION_LEDGER.jsonl"
    _append_ledger(
        ledger,
        {
            "event": "CAMPAIGN_STARTED",
            "run_id": run_id,
            "max_jobs": 3,
            "max_pubs": 2340,
            "max_shots": TOTAL_SHOTS,
        },
    )

    cumulative_job_usage_seconds = 0.0
    job_records = []
    for model_id in MODEL_ORDER:
        model_meta = next(
            item for item in manifest["models"] if item["model_id"] == model_id
        )
        usage_seconds, record = _submit_one_model(
            service=service,
            integrity=integrity,
            model_meta=model_meta,
            y_validation=y_validation,
            seconds_per_model=seconds_per_model,
            remaining_models=MODEL_ORDER[MODEL_ORDER.index(model_id):],
            conservative_seconds_used=cumulative_job_usage_seconds,
            initial_quota=initial["quota"],
            run_dir=run_dir,
        )
        cumulative_job_usage_seconds += usage_seconds
        job_records.append(record)
        remaining_models = MODEL_ORDER[MODEL_ORDER.index(model_id) + 1:]
        if remaining_models:
            quota_after = _quota(service)
            budget_after = _check_budget(
                quota_after,
                remaining_models,
                seconds_per_model,
                cumulative_job_usage_seconds,
                initial["quota"],
            )
            _append_ledger(
                ledger,
                {
                    "event": "REMAINING_RESOURCE_GATE_PASSED",
                    "after_model": model_id,
                    "budget_gate": budget_after,
                },
            )
            print(
                f"Remaining gate PASS after {model_id}: "
                f"{budget_after['estimated_remaining_seconds']:.3f}s/"
                f"{budget_after['estimated_remaining_ru_at_1_ru_per_minute']:.6f}RU "
                f"within 75% of effective available resources",
                flush=True,
            )
    _write_json_new(
        run_dir / "CAMPAIGN_JOBS.json",
        {
            "run_id": run_id,
            "job_count": len(job_records),
            "jobs": job_records,
            "total_pubs": sum(record["pubs_received"] for record in job_records),
            "total_shots": sum(record["shots_received_total"] for record in job_records),
            "total_job_usage_seconds": cumulative_job_usage_seconds,
            "sampler_run_calls": len(job_records),
            "jobs_submitted": True,
            "test_accessed": False,
        },
    )
    _append_ledger(
        ledger,
        {
            "event": "CAMPAIGN_JOBS_COMPLETE",
            "run_id": run_id,
            "job_count": len(job_records),
            "total_pubs": sum(record["pubs_received"] for record in job_records),
            "total_shots": sum(record["shots_received_total"] for record in job_records),
        },
    )
    print(f"Campaign jobs complete; raw counts and ledger: {run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--execute-authorized", action="store_true")
    args = parser.parse_args()
    execute_campaign(check_only=args.check_only)


if __name__ == "__main__":
    main()
