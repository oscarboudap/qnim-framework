"""Prepare and audit the frozen 650-example Q8 validation campaign offline.

This script queries IBM backend metadata and account usage, but never creates a
Sampler or submits a Runtime job.
"""

from __future__ import annotations

import json
import math
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import qpy, transpile
from qiskit.quantum_info import Operator
from qiskit_ibm_runtime import QiskitRuntimeService

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_qnim_q8_physical_canary import (  # noqa: E402
    BASE_DIR,
    MODEL_DIR,
    N_QUBITS,
    OUTPUT_DIR as CANARY_DIR,
    READOUT_BASES,
    _array_sha256,
    _bound_measurement_circuits,
    _current_target_snapshot,
    _file_sha256,
    _load_frozen_assets,
    _logicalized_compiled_circuit,
)
from scripts.submit_qnim_q8_physical_canary import (  # noqa: E402
    BACKEND_NAME,
    EXPECTED_LAYOUT,
    INSTANCE_NAME,
    MODEL_ID,
    _current_backend_snapshot,
    _read_json,
    _verify_frozen_assets,
    _verify_target_compatibility,
)
from src.ibm_credentials import get_ibm_quantum_token  # noqa: E402

RECOVERY_DIR = BASE_DIR / "q8_readout_recovery_v1"
DATASET_DIR = ROOT / "results" / "scaling_study" / "qnim_q1_6_dataset_v2_pca64"
CLASSIFICATION_DIR = (
    CANARY_DIR
    / "classifications"
    / "qpu_readout_20261127T170005Z_d305a331"
)
OUTPUT_ROOT = BASE_DIR / "q8_full_validation" / "preflights"
N_CLASSES = 13
N_EXAMPLES = 650
N_FEATURES = 45
SHOTS_PER_PUB = 128
EXPECTED_PUBS = N_EXAMPLES * len(READOUT_BASES)
TRANSPILE_BATCH_SIZE = 25
TRANSPILE_SEED = 20261127


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _validate_local_assets() -> dict[str, Any]:
    canary_assets = _verify_frozen_assets()
    model_manifest, readout_manifest, state, features, _ = _load_frozen_assets()
    feature_manifest = _read_json(RECOVERY_DIR / "Q8_FEATURE_MANIFEST.json")
    dataset_manifest_path = DATASET_DIR / "dataset_manifest.json"
    dataset_manifest = _read_json(dataset_manifest_path)
    readout_manifest_path = RECOVERY_DIR / "Q8_READOUT_MANIFEST.json"
    feature_manifest_path = RECOVERY_DIR / "Q8_FEATURE_MANIFEST.json"
    model_manifest_path = MODEL_DIR / "Q8_MODEL_MANIFEST.json"
    readout_path = RECOVERY_DIR / readout_manifest["readout_states"]["file"]
    feature_path = RECOVERY_DIR / feature_manifest["feature_archive"]["file"]
    model_state_path = MODEL_DIR / model_manifest["model_state_file"]
    canary_manifest_path = CANARY_DIR / "Q8_ISA_CIRCUIT_MANIFEST.json"
    canary_manifest = _read_json(canary_manifest_path)

    if model_manifest.get("model_id") != "QNIM_Q8_HW_V1":
        raise ValueError("Unexpected frozen source model")
    if model_manifest.get("dataset", {}).get("test_accessed") is not False:
        raise ValueError("Frozen model does not certify exclusion of TEST")
    if readout_manifest.get("test_accessed") is not False:
        raise ValueError("Readout manifest does not certify exclusion of TEST")
    if feature_manifest.get("test_accessed") is not False:
        raise ValueError("Feature manifest does not certify exclusion of TEST")
    if dataset_manifest.get("dataset_id") != "QNIM_Q1_6_DATASET_V2_PCA64":
        raise ValueError("Unexpected source dataset")
    if dataset_manifest.get("status") != "immutable_complete":
        raise ValueError("Source dataset is not marked immutable_complete")

    if _file_sha256(dataset_manifest_path) != feature_manifest.get(
        "dataset_manifest_sha256"
    ):
        raise ValueError("V2 dataset manifest hash differs from frozen features")
    source_hashes = feature_manifest.get("source_dataset_file_sha256", {})
    if source_hashes != dataset_manifest.get("file_sha256"):
        raise ValueError("Feature and dataset manifests disagree on source hashes")
    for name, expected in source_hashes.items():
        if _file_sha256(DATASET_DIR / name) != expected:
            raise ValueError(f"V2 dataset artifact hash mismatch: {name}")

    with np.load(feature_path, allow_pickle=False) as archive:
        if any("test" in name.casefold() for name in archive.files):
            raise ValueError("Frozen feature archive unexpectedly contains TEST data")
        for name, expected in feature_manifest["feature_archive"][
            "array_sha256"
        ].items():
            if _array_sha256(archive[name]) != expected:
                raise ValueError(f"Frozen validation array hash mismatch: {name}")
        angles = archive["X_validation_angles"].copy()
        labels = archive["y_validation"].astype(np.int64, copy=True)
        mps_features = archive["quantum_validation_trained_theta"].copy()

    with np.load(model_state_path, allow_pickle=False) as archive:
        for name, expected in model_manifest["component_sha256"].items():
            if _array_sha256(archive[name]) != expected:
                raise ValueError(f"Frozen model component hash mismatch: {name}")
    if angles.shape != (N_EXAMPLES, N_QUBITS):
        raise ValueError(f"Expected 650 frozen Q8 input vectors; got {angles.shape}")
    if labels.shape != (N_EXAMPLES,):
        raise ValueError(f"Expected 650 validation labels; got {labels.shape}")
    if mps_features.shape != (N_EXAMPLES, N_FEATURES):
        raise ValueError(
            f"Expected 650 frozen 45-feature MPS vectors; got {mps_features.shape}"
        )
    if not np.isfinite(angles).all() or not np.isfinite(mps_features).all():
        raise ValueError("Frozen validation inputs/features contain non-finite values")
    class_counts = np.bincount(labels, minlength=N_CLASSES)
    if not np.array_equal(class_counts, np.full(N_CLASSES, 50)):
        raise ValueError(f"Validation class counts are not 50 each: {class_counts}")

    source_dataset_labels = np.load(
        DATASET_DIR / "y_val.npy", allow_pickle=False
    ).astype(np.int64, copy=False)
    if not np.array_equal(labels, source_dataset_labels):
        raise ValueError("Frozen feature labels differ from the V2 validation labels")

    readout_hash = _file_sha256(readout_path)
    theta_hash = _array_sha256(state["theta"])
    canary_components = canary_manifest.get("model_components", {})
    if (
        canary_manifest.get("model_id") != MODEL_ID
        or canary_components.get("new_readout_archive_sha256") != readout_hash
        or canary_components.get("trained_theta_sha256") != theta_hash
        or readout_manifest["theta_variants"]["trained"]["theta_sha256"]
        != theta_hash
    ):
        raise ValueError("Frozen readout/theta differs from the original Q8 canary")
    classification_integrity_path = (
        CLASSIFICATION_DIR / "Q8_CLASSIFICATION_INTEGRITY.json"
    )
    classification_integrity = _read_json(classification_integrity_path)
    classification_inputs = classification_integrity[
        "input_sha256_and_array_hashes"
    ]
    if (
        classification_integrity.get("model_id") != MODEL_ID
        or classification_inputs.get("readout_archive_sha256") != readout_hash
        or classification_inputs.get("model_component_array_sha256", {}).get(
            "theta"
        )
        != theta_hash
    ):
        raise ValueError(
            "Frozen readout/theta differs from the completed first-canary classification"
        )

    artifact_paths = {
        "dataset_manifest": dataset_manifest_path,
        "model_manifest": model_manifest_path,
        "model_state": model_state_path,
        "readout_manifest": readout_manifest_path,
        "readout_archive": readout_path,
        "feature_manifest": feature_manifest_path,
        "feature_archive": feature_path,
        "canary_isa_manifest": canary_manifest_path,
        "first_classification_integrity": classification_integrity_path,
    }
    return {
        "angles": angles,
        "labels": labels,
        "mps_features": mps_features,
        "class_counts": class_counts.astype(int).tolist(),
        "dataset_id": dataset_manifest["dataset_id"],
        "source_hashes": {
            name: _file_sha256(path) for name, path in artifact_paths.items()
        },
        "readout_archive_sha256": readout_hash,
        "trained_theta_array_sha256": theta_hash,
        "model_state_sha256": _file_sha256(model_state_path),
        "feature_archive_sha256": _file_sha256(feature_path),
        "feature_array_hashes": feature_manifest["feature_archive"][
            "array_sha256"
        ],
        "canary_hashes": canary_assets["hashes"],
        "feature_manifest": feature_manifest,
        "model_manifest": model_manifest,
    }


def _connect_for_metadata() -> tuple[QiskitRuntimeService, Any]:
    token = get_ibm_quantum_token()
    if not token:
        raise RuntimeError("IBM_QUANTUM_TOKEN is unavailable for metadata preflight")
    try:
        service = QiskitRuntimeService(
            channel="ibm_quantum_platform",
            token=token,
            instance=INSTANCE_NAME,
        )
    finally:
        del token
    backend = service.backend(BACKEND_NAME)
    if str(backend.name) != BACKEND_NAME:
        raise RuntimeError("Runtime returned a backend other than ibm_marrakesh")
    return service, backend


def _job_plan(backend: Any) -> dict[str, Any]:
    configuration = backend.configuration()
    max_pubs = getattr(configuration, "max_experiments", None)
    max_shots = getattr(configuration, "max_shots", None)
    if max_pubs is None or int(max_pubs) <= 0:
        return {
            "pub_limit_per_job": None,
            "shots_limit_per_circuit": (
                None if max_shots is None else int(max_shots)
            ),
            "required_jobs": None,
            "per_job_pubs": [],
            "per_job_shots": [],
            "status": "UNDETERMINED: backend exposes no positive max_experiments",
        }
    max_pubs = int(max_pubs)
    job_count = math.ceil(EXPECTED_PUBS / max_pubs)
    pubs_by_job = [
        min(max_pubs, EXPECTED_PUBS - index * max_pubs)
        for index in range(job_count)
    ]
    shots_by_job = [count * SHOTS_PER_PUB for count in pubs_by_job]
    shots_ok = max_shots is None or SHOTS_PER_PUB <= int(max_shots)
    return {
        "pub_limit_per_job": max_pubs,
        "shots_limit_per_circuit": (
            None if max_shots is None else int(max_shots)
        ),
        "required_jobs": job_count,
        "per_job_pubs": pubs_by_job,
        "per_job_shots": shots_by_job,
        "all_jobs_within_advertised_limits": bool(shots_ok),
        "account_concurrent_job_limit": None,
        "status": (
            "COMPUTED_FROM_BACKEND_MAX_EXPERIMENTS"
            if shots_ok
            else "BLOCKED: shots per circuit exceed backend max_shots"
        ),
    }


def _save_and_check_circuit(
    circuit: Any,
    logical: Any,
    info: dict[str, Any],
    target: Any,
    output_dir: Path,
) -> dict[str, Any]:
    if circuit.num_parameters != 0:
        raise RuntimeError(f"{info['circuit_id']} retains free parameters")
    if circuit.layout is None:
        raise RuntimeError(f"{info['circuit_id']} has no ISA layout")
    final_layout = [
        int(value)
        for value in circuit.layout.final_index_layout(filter_ancillas=True)
    ]
    if final_layout != EXPECTED_LAYOUT:
        raise RuntimeError(f"{info['circuit_id']} changed the frozen physical layout")

    counts = {str(name): int(count) for name, count in circuit.count_ops().items()}
    unknown = set(counts) - set(target.operation_names) - {"barrier"}
    if unknown:
        raise RuntimeError(
            f"{info['circuit_id']} contains operations outside Target: {sorted(unknown)}"
        )
    two_qubit_names = {
        item.operation.name for item in circuit.data
        if item.operation.num_qubits == 2
    }
    if two_qubit_names - {"cz"}:
        raise RuntimeError(
            f"{info['circuit_id']} has unsupported two-qubit gates: "
            f"{sorted(two_qubit_names)}"
        )

    measurement_map = []
    for item in circuit.data:
        if item.operation.name == "barrier":
            continue
        qargs = tuple(circuit.find_bit(qubit).index for qubit in item.qubits)
        if not target.instruction_supported(item.operation.name, qargs):
            raise RuntimeError(
                f"Target does not support {item.operation.name} on {qargs}"
            )
        if item.operation.name == "measure":
            physical = qargs[0]
            classical = circuit.find_bit(item.clbits[0]).index
            if physical not in EXPECTED_LAYOUT:
                raise RuntimeError(f"Unexpected measured physical qubit {physical}")
            logical_index = EXPECTED_LAYOUT.index(physical)
            measurement_map.append(
                {
                    "logical_qubit": logical_index,
                    "physical_qubit": physical,
                    "classical_bit": classical,
                }
            )
    measurement_map.sort(key=lambda row: row["logical_qubit"])
    if len(measurement_map) != N_QUBITS or any(
        row["logical_qubit"] != row["classical_bit"]
        for row in measurement_map
    ):
        raise RuntimeError(f"{info['circuit_id']} changed q[i] -> c[i] mapping")

    if info["basis"] in READOUT_BASES and info["validation_row_index"] == 0:
        logicalized = _logicalized_compiled_circuit(circuit, final_layout)
        expected_operator = Operator(logical.remove_final_measurements(inplace=False))
        actual_operator = Operator(
            logicalized.remove_final_measurements(inplace=False)
        )
        if not expected_operator.equiv(actual_operator):
            raise RuntimeError(
                f"Logical/ISA unitary equivalence failed for {info['basis']}"
            )

    path = output_dir / f"{info['circuit_id']}.qpy"
    with path.open("xb") as stream:
        qpy.dump(circuit, stream)
    qpy_hash = _file_sha256(path)
    with path.open("rb") as stream:
        restored = qpy.load(stream)
    if len(restored) != 1 or restored[0].name != info["circuit_id"]:
        raise RuntimeError(f"QPY round-trip failed for {info['circuit_id']}")
    expected_metadata = {
        key: value for key, value in info.items() if key != "circuit_id"
    }
    if (
        restored[0].num_parameters != 0
        or restored[0].metadata != expected_metadata
    ):
        raise RuntimeError(f"QPY metadata/parameter verification failed: {path.name}")
    return {
        **info,
        "qpy_file": path.name,
        "qpy_sha256": qpy_hash,
        "physical_qubits": EXPECTED_LAYOUT,
        "measurement_map": measurement_map,
        "depth": int(circuit.depth()),
        "operation_counts": counts,
        "two_qubit_gate_names": sorted(two_qubit_names),
    }


def run_preflight() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"q8_full_validation_preflight_{timestamp}_{uuid.uuid4().hex[:8]}"
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    circuit_dir = run_dir / "Q8_PREPARED_CIRCUITS"
    circuit_dir.mkdir()
    try:
        local = _validate_local_assets()
        labels = local["labels"]
        selected = [
            {
                "validation_row_index": int(row),
                "class_id": int(labels[row]),
            }
            for row in range(N_EXAMPLES)
        ]
        logical_circuits, metadata = _bound_measurement_circuits(
            local["angles"], _load_frozen_assets()[2]["theta"], selected, labels
        )
        if len(logical_circuits) != EXPECTED_PUBS:
            raise RuntimeError(
                f"Expected {EXPECTED_PUBS} logical circuits; "
                f"constructed {len(logical_circuits)}"
            )
        expected_ids = {
            f"val_c{int(labels[row]):02d}_row{row:03d}_{basis}"
            for row in range(N_EXAMPLES)
            for basis in READOUT_BASES
        }
        actual_ids = {item["circuit_id"] for item in metadata}
        if actual_ids != expected_ids or len(actual_ids) != EXPECTED_PUBS:
            raise RuntimeError("Logical circuit IDs are not a unique full validation set")

        service, backend = _connect_for_metadata()
        current = _current_backend_snapshot(backend)
        if (
            not current["backend"]["operational"]
            or current["backend"]["name"] != BACKEND_NAME
        ):
            raise RuntimeError("ibm_marrakesh is not operational")
        compatibility = _verify_target_compatibility(
            backend, _verify_frozen_assets(), current
        )
        usage = service.usage()
        usage_limit_ru = usage.get("usage_limit_ru")
        usage_consumed_ru = usage.get("usage_consumed_ru")
        usage_remaining_ru = (
            None
            if usage_limit_ru is None or usage_consumed_ru is None
            else float(usage_limit_ru) - float(usage_consumed_ru)
        )
        usage_summary = {
            key: usage.get(key)
            for key in (
                "usage_period",
                "usage_limit_ru",
                "usage_consumed_ru",
                "usage_limit_seconds",
                "usage_consumed_seconds",
                "usage_remaining_seconds",
                "usage_limit_reached",
            )
        }
        usage_summary["usage_remaining_ru"] = usage_remaining_ru
        limits = _job_plan(backend)
        if limits["required_jobs"] is None or not limits.get(
            "all_jobs_within_advertised_limits", False
        ):
            raise RuntimeError(f"Backend job limits cannot support the plan: {limits}")

        coupling_map = backend.coupling_map
        if coupling_map is None:
            raise RuntimeError("Current backend exposes no coupling map")
        current_edges = {
            tuple(sorted(edge))
            for edge in current["coupling_map"]["directed_edges"]
        }
        if any(
            tuple(sorted(edge)) not in current_edges
            for edge in zip(EXPECTED_LAYOUT, EXPECTED_LAYOUT[1:])
        ):
            raise RuntimeError("Frozen Q8 layout is no longer connected")

        compiled_entries = []
        equivalence_bases: set[str] = set()
        for start in range(0, EXPECTED_PUBS, TRANSPILE_BATCH_SIZE):
            stop = min(start + TRANSPILE_BATCH_SIZE, EXPECTED_PUBS)
            compiled_batch = transpile(
                logical_circuits[start:stop],
                backend=backend,
                initial_layout=EXPECTED_LAYOUT,
                optimization_level=3,
                seed_transpiler=TRANSPILE_SEED,
                approximation_degree=1.0,
            )
            if len(compiled_batch) != stop - start:
                raise RuntimeError("Transpiler returned an unexpected batch size")
            for logical, compiled, info in zip(
                logical_circuits[start:stop],
                compiled_batch,
                metadata[start:stop],
            ):
                expected_metadata = {
                    key: value for key, value in info.items() if key != "circuit_id"
                }
                if (
                    compiled.name != info["circuit_id"]
                    or compiled.metadata != expected_metadata
                ):
                    raise RuntimeError(
                        f"Transpiler changed circuit identity: {info['circuit_id']}"
                    )
                compiled_entries.append(
                    _save_and_check_circuit(
                        compiled, logical, info, backend.target, circuit_dir
                    )
                )
                if info["validation_row_index"] == 0:
                    equivalence_bases.add(info["basis"])

        if len(compiled_entries) != EXPECTED_PUBS:
            raise RuntimeError("Not all 1,950 ISA circuits were compiled and saved")
        if equivalence_bases != set(READOUT_BASES):
            raise RuntimeError("Expected unitary-equivalence checks for Z, X and Y")

        current_snapshot_path = run_dir / "Q8_CURRENT_CALIBRATION.json"
        with current_snapshot_path.open("x", encoding="utf-8") as stream:
            json.dump(current, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        circuit_manifest = {
            "run_id": run_id,
            "backend": BACKEND_NAME,
            "instance": INSTANCE_NAME,
            "model_id": MODEL_ID,
            "layout": EXPECTED_LAYOUT,
            "bases_order": list(READOUT_BASES),
            "examples": N_EXAMPLES,
            "class_counts": local["class_counts"],
            "circuits": EXPECTED_PUBS,
            "shots_per_circuit": SHOTS_PER_PUB,
            "total_requested_shots": EXPECTED_PUBS * SHOTS_PER_PUB,
            "transpile": {
                "optimization_level": 3,
                "approximation_degree": 1.0,
                "seed_transpiler": TRANSPILE_SEED,
                "batch_size": TRANSPILE_BATCH_SIZE,
            },
            "logical_isa_equivalence_bases": sorted(equivalence_bases),
            "compiled_circuits": compiled_entries,
            "source_hashes": local["source_hashes"],
            "frozen_readout_archive_sha256": local["readout_archive_sha256"],
            "frozen_trained_theta_sha256": local["trained_theta_array_sha256"],
            "current_calibration_snapshot_sha256": _file_sha256(
                current_snapshot_path
            ),
            "jobs_submitted": 0,
            "sampler_initialized": False,
            "sampler_run_called": False,
        }
        _write_json(run_dir / "Q8_FULL_VALIDATION_CIRCUIT_MANIFEST.json", circuit_manifest)
        result = {
            "run_id": run_id,
            "status": "PREFLIGHT_COMPLETE_AWAITING_EXPLICIT_AUTHORIZATION",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "backend": current["backend"],
            "instance": INSTANCE_NAME,
            "model_id": MODEL_ID,
            "layout": EXPECTED_LAYOUT,
            "validation_examples": N_EXAMPLES,
            "class_counts": local["class_counts"],
            "logical_input_vectors": [N_EXAMPLES, N_QUBITS],
            "mps_comparison_vectors": [N_EXAMPLES, N_FEATURES],
            "bases": list(READOUT_BASES),
            "circuits_and_pubs": EXPECTED_PUBS,
            "shots_per_pub": SHOTS_PER_PUB,
            "total_shots": EXPECTED_PUBS * SHOTS_PER_PUB,
            "required_jobs": limits["required_jobs"],
            "job_plan": limits,
            "runtime_usage": usage_summary,
            "quota_sufficiency": "UNKNOWN: Runtime does not provide a per-campaign estimate",
            "duration_estimate_seconds": None,
            "duration_estimate_reason": (
                "Backend and usage metadata do not estimate queued job duration "
                "or QPU runtime for these PUBs."
            ),
            "target_compatibility": compatibility,
            "isa_circuits_prepared_and_verified": len(compiled_entries),
            "measurement_mapping": "logical q[i] -> classical c[i]",
            "logical_isa_equivalence_bases": sorted(equivalence_bases),
            "frozen_readout_archive_sha256": local["readout_archive_sha256"],
            "frozen_trained_theta_sha256": local["trained_theta_array_sha256"],
            "source_hashes": local["source_hashes"],
            "test_accessed": False,
            "model_or_preprocessing_modified": False,
            "sampler_initialized": False,
            "sampler_run_called": False,
            "jobs_submitted": 0,
            "prepared_circuit_manifest": "Q8_FULL_VALIDATION_CIRCUIT_MANIFEST.json",
            "current_calibration_snapshot": "Q8_CURRENT_CALIBRATION.json",
        }
        _write_json(run_dir / "Q8_FULL_VALIDATION_PREFLIGHT.json", result)
        _write_report(run_dir / "Q8_FULL_VALIDATION_PREFLIGHT.md", result)
        print(f"Preflight complete: {run_dir}")
        print(
            f"Validation: 650 examples, 50/class; 1,950 circuits/PUBs; "
            f"{EXPECTED_PUBS * SHOTS_PER_PUB:,} shots."
        )
        print(f"Backend limits imply {limits['required_jobs']} jobs.")
        print(
            f"Open-instance remaining: {usage_remaining_ru} RU, "
            f"{usage_summary.get('usage_remaining_seconds')} seconds; "
            "campaign sufficiency is not estimable from IBM metadata."
        )
        print("Sampler initialized: no; jobs submitted: 0.")
        return run_dir
    except Exception as exc:
        blocked = {
            "run_id": run_id,
            "status": "PREFLIGHT_BLOCKED",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "sampler_initialized": False,
            "sampler_run_called": False,
            "jobs_submitted": 0,
        }
        _write_json(run_dir / "Q8_FULL_VALIDATION_PREFLIGHT_BLOCKED.json", blocked)
        raise


def _write_report(path: Path, result: dict[str, Any]) -> None:
    usage = result["runtime_usage"]
    jobs = result["job_plan"]
    calibration_changes = result["target_compatibility"][
        "calibration_changes_on_used_qubits_or_gates"
    ]
    calibration_detail = (
        "; ".join(
            f"{item['kind']} q{item['qubit']}: "
            f"{item['stored']:.6f}->{item['current']:.6f}"
            if item["kind"] == "readout_error"
            else (
                f"{item['kind']} {item['qubits']}: "
                f"{item['stored']:.6f}->{item['current']:.6f}"
            )
            for item in calibration_changes
        )
        if calibration_changes
        else "no used-qubit or used-gate calibration values changed"
    )
    report = f"""# QNIM Q8 full validation — preflight only

## Status

**{result['status']}**. No Sampler was initialized and no Runtime job was submitted.
This report is the required stop point; execution requires separate explicit authorization.

## Frozen design and data gates

- Model: `{result['model_id']}`; backend/instance: `{result['backend']['name']}` / `{result['instance']}`.
- Frozen layout: `{result['layout']}`; qubits: 8; measurement bases: Z, X, Y.
- Validation set: {result['validation_examples']} examples; class counts: `{result['class_counts']}` (50 each).
- Available frozen inputs: {result['logical_input_vectors'][0]} vectors × {result['logical_input_vectors'][1]} angles.
- Frozen MPS vectors for comparison: {result['mps_comparison_vectors'][0]} × {result['mps_comparison_vectors'][1]}.
- Model/readout/theta, feature archive, original canary circuits and source dataset hashes were checked. The selected readout archive and trained theta hashes match those used by the first Q8 canary.
- PCA, scaler, theta, readout and labels were not fitted or changed. TEST was not accessed.
- This V2 validation set has already been used in exploratory readout experiments; any later statistical result is exploratory, not an independent confirmation.

## Prepared circuit gates

- Prepared and serialized: **{result['isa_circuits_prepared_and_verified']} ISA circuits/PUBs**.
- Shots: {result['shots_per_pub']} per PUB; total **{result['total_shots']:,}**.
- PUB identity coverage: all 650 validation rows × Z/X/Y, with no duplicate circuit IDs.
- Measurement mapping: `{result['measurement_mapping']}`.
- Logical/ISA unitary equivalence checked for bases: `{result['logical_isa_equivalence_bases']}`.
- Current backend status: operational `{result['backend']['operational']}`, pending jobs {result['backend']['pending_jobs']}; calibration last updated `{result['backend']['calibration_last_update']}`.
- Current Target support, connected layout, native operations, and measurement mapping passed for all compiled circuits.
- Calibration changed since the stored snapshot: `{result['target_compatibility']['calibration_changed']}`; compatibility check: `{result['target_compatibility']['compatible']}`. Changes: {calibration_detail}. Large readout-error changes can affect comparability with the earlier canary.

## IBM limits, quota, and job plan

- Advertised maximum circuits/PUBs per job: {jobs['pub_limit_per_job']}; maximum shots per circuit: {jobs['shots_limit_per_circuit']}.
- Required jobs under the advertised circuit cap: **{jobs['required_jobs']}**; PUBs/job: `{jobs['per_job_pubs']}`; shots/job: `{jobs['per_job_shots']}`.
- Runtime usage for the current open-instance period: {usage.get('usage_consumed_ru')} / {usage.get('usage_limit_ru')} RU consumed/limit; **{usage.get('usage_remaining_ru')} RU available**; {usage.get('usage_remaining_seconds')} / {usage.get('usage_limit_seconds')} seconds remaining.
- `quota_sufficiency`: **{result['quota_sufficiency']}**. The account API reports remaining allowance but not this campaign's estimated RU/seconds; therefore availability is not certified as sufficient.
- Estimated execution duration: **not available**. IBM metadata provides no per-campaign queue or QPU runtime estimate.
- No advertised account-level concurrent-job limit was returned; the required seven jobs follow from the backend's 300-circuit job cap, not from a guessed account limit.

## Artifacts and authorization gate

- Prepared-circuit manifest: `{result['prepared_circuit_manifest']}`.
- Current sanitized calibration/Target snapshot: `{result['current_calibration_snapshot']}`.
- Preflight JSON: `Q8_FULL_VALIDATION_PREFLIGHT.json`.

**No circuits have been sent.** The QPU campaign must not start until the investigator reviews this budget and explicitly authorizes it. No results or prediction metrics were generated.
"""
    with path.open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    run_preflight()
