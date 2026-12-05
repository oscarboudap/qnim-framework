"""Submit the frozen Q8 physical feature-transfer canary to IBM Marrakesh.

Dry-run is metadata-only. Submission is guarded by explicit CLI authorization,
an append-only ledger, a one-submission lock, and immutable run directories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import qpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ibm_credentials import get_ibm_quantum_token  # noqa: E402

BASE_DIR = ROOT / "results" / "hardware_research" / "qnim_v2_real_qpu"
CANARY_DIR = BASE_DIR / "q8_first_physical_canary"
MODEL_DIR = BASE_DIR / "q8_first_hardware"
RECOVERY_DIR = BASE_DIR / "q8_readout_recovery_v1"
EXECUTION_DIR = CANARY_DIR / "execution"
BACKEND_NAME = "ibm_marrakesh"
INSTANCE_NAME = "open-instance"
MODEL_ID = "QNIM_Q8_HW_V1_TRAINED_THETA_NEW_READOUT"
EXPECTED_LAYOUT = [97, 107, 108, 109, 118, 129, 128, 127]
EXPECTED_CLASSES = 13
EXPECTED_BASES = ("Z", "X", "Y")
EXPECTED_PUBS = 39
SHOTS_PER_PUB = 128
MAX_TOTAL_SHOTS = 4_992
MAX_JOBS = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if path.exists() else "x"
    with path.open(mode, encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _new_run_directory(prefix: str) -> tuple[str, Path]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{prefix}_{timestamp}_{uuid.uuid4().hex[:8]}"
    run_dir = EXECUTION_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir


def _verify_frozen_assets() -> dict[str, Any]:
    isa_path = CANARY_DIR / "Q8_ISA_CIRCUIT_MANIFEST.json"
    budget_path = CANARY_DIR / "Q8_PHYSICAL_CANARY_BUDGET.json"
    calibration_path = CANARY_DIR / "Q8_MARRAKESH_CALIBRATION.json"
    source_manifest_path = MODEL_DIR / "Q8_MODEL_MANIFEST.json"
    readout_manifest_path = RECOVERY_DIR / "Q8_READOUT_MANIFEST.json"
    feature_manifest_path = RECOVERY_DIR / "Q8_FEATURE_MANIFEST.json"

    isa = _read_json(isa_path)
    budget = _read_json(budget_path)
    calibration = _read_json(calibration_path)
    source_manifest = _read_json(source_manifest_path)
    readout_manifest = _read_json(readout_manifest_path)
    feature_manifest = _read_json(feature_manifest_path)

    if isa.get("model_id") != MODEL_ID:
        raise ValueError("ISA manifest does not name the selected frozen model")
    if source_manifest.get("model_id") != "QNIM_Q8_HW_V1":
        raise ValueError("Unexpected frozen source model")
    if not source_manifest.get("frozen"):
        raise ValueError("Source model is not frozen")
    if source_manifest.get("dataset", {}).get("test_accessed") is not False:
        raise ValueError("Source model manifest does not certify TEST exclusion")
    if readout_manifest.get("frozen_source_model_modified") is not False:
        raise ValueError("Readout recovery reports a modified source model")
    if readout_manifest.get("test_accessed") is not False:
        raise ValueError("Readout manifest does not certify TEST exclusion")
    if feature_manifest.get("test_accessed") is not False:
        raise ValueError("Feature manifest does not certify TEST exclusion")
    if isa.get("authorization", {}).get("jobs_submitted") is not False:
        raise ValueError("Canary manifest already records a submitted job")
    if budget.get("jobs_submitted") != 0:
        raise ValueError("Canary budget already records a submitted job")
    if calibration.get("jobs_submitted") is not False:
        raise ValueError("Stored calibration snapshot is not metadata-only")

    model_hashes = budget.get("model_hashes", {})
    source_model_hash = _sha256_file(source_manifest_path)
    if model_hashes.get("source_model_manifest_sha256") != source_model_hash:
        raise ValueError("Frozen model manifest hash differs from the budget")

    state_path = MODEL_DIR / source_manifest["model_state_file"]
    state_hash = _sha256_file(state_path)
    if state_hash != source_manifest.get("model_state_sha256"):
        raise ValueError("Frozen model-state archive hash mismatch")
    if state_hash != model_hashes.get("source_model_state_sha256"):
        raise ValueError("Frozen model-state hash differs from the budget")
    with np.load(state_path, allow_pickle=False) as archive:
        for name, expected in source_manifest["component_sha256"].items():
            if _array_sha256(archive[name]) != expected:
                raise ValueError(f"Frozen model component hash mismatch: {name}")

    trained_theta_hash = source_manifest["component_sha256"]["theta"]
    if trained_theta_hash != readout_manifest["theta_variants"]["trained"][
        "theta_sha256"
    ]:
        raise ValueError("Readout manifest references different trained theta")
    if trained_theta_hash != model_hashes.get("theta_trained_array_sha256"):
        raise ValueError("Trained theta hash differs from the canary budget")

    readout_path = RECOVERY_DIR / readout_manifest["readout_states"]["file"]
    readout_hash = _sha256_file(readout_path)
    if readout_hash != readout_manifest["readout_states"]["sha256"]:
        raise ValueError("New readout archive hash mismatch")
    if readout_hash != model_hashes.get("readout_archive_sha256"):
        raise ValueError("New readout archive hash differs from the budget")
    with np.load(readout_path, allow_pickle=False) as archive:
        for name, expected in model_hashes["readout_trained_arrays_sha256"].items():
            if _array_sha256(archive[name]) != expected:
                raise ValueError(f"Readout component hash mismatch: {name}")

    feature_path = RECOVERY_DIR / feature_manifest["feature_archive"]["file"]
    feature_hash = _sha256_file(feature_path)
    if feature_hash != feature_manifest["feature_archive"]["sha256"]:
        raise ValueError("Feature archive hash mismatch")
    if feature_hash != model_hashes.get("feature_archive_sha256"):
        raise ValueError("Feature archive hash differs from the budget")
    with np.load(feature_path, allow_pickle=False) as archive:
        for name, expected in feature_manifest["feature_archive"][
            "array_sha256"
        ].items():
            if _array_sha256(archive[name]) != expected:
                raise ValueError(f"Frozen feature-array hash mismatch: {name}")
        if any("test" in name.casefold() for name in archive.files):
            raise ValueError("Feature archive unexpectedly contains TEST arrays")

    source_components = isa.get("model_components", {})
    expected_components = {
        "frozen_model_state_sha256": state_hash,
        "trained_theta_sha256": trained_theta_hash,
        "pca_mean_sha256": model_hashes["pca_mean_array_sha256"],
        "pca_components_sha256": model_hashes["pca_components_array_sha256"],
        "scaler_mean_sha256": model_hashes["scaler_mean_array_sha256"],
        "scaler_scale_sha256": model_hashes["scaler_scale_array_sha256"],
        "new_readout_archive_sha256": readout_hash,
        "feature_archive_sha256": feature_hash,
    }
    if source_components != expected_components:
        raise ValueError("ISA manifest model hashes do not match frozen artifacts")

    if budget.get("backend", {}).get("name") != BACKEND_NAME:
        raise ValueError("Budget names a different backend")
    if (
        budget.get("calibration_snapshot_captured_at_utc")
        != calibration.get("captured_at_utc")
        or isa.get("backend", {}).get("snapshot_captured_at_utc")
        != calibration.get("captured_at_utc")
        or budget.get("calibration_last_update")
        != calibration.get("backend", {}).get("calibration_last_update")
        or isa.get("backend", {}).get("calibration_last_update")
        != calibration.get("backend", {}).get("calibration_last_update")
    ):
        raise ValueError("Stored calibration does not match the ISA/budget references")
    if budget.get("initial_layout") != EXPECTED_LAYOUT:
        raise ValueError("Budget layout differs from the authorized layout")
    if isa.get("layout_selection", {}).get("selected_initial_layout") != EXPECTED_LAYOUT:
        raise ValueError("ISA manifest initial layout differs from the authorized layout")
    if isa.get("layout_selection", {}).get("selected_final_layout") != EXPECTED_LAYOUT:
        raise ValueError("ISA manifest final layout differs from the authorized layout")

    entries = isa.get("transpilation", {}).get("compiled_circuits", [])
    if len(entries) != EXPECTED_PUBS:
        raise ValueError(f"Expected {EXPECTED_PUBS} ISA circuits/PUBs")
    if budget.get("measurement_circuits") != EXPECTED_PUBS:
        raise ValueError("Budget circuit count is not exactly 39")
    if isa.get("circuit_protocol", {}).get("circuits") != EXPECTED_PUBS:
        raise ValueError("ISA protocol circuit count is not exactly 39")
    if isa.get("circuit_protocol", {}).get("shots_per_circuit") != SHOTS_PER_PUB:
        raise ValueError("ISA protocol shot count is not exactly 128")
    if isa.get("circuit_protocol", {}).get("total_shots") != MAX_TOTAL_SHOTS:
        raise ValueError("ISA protocol total shots differ from the canary cap")
    if budget.get("total_shots") != MAX_TOTAL_SHOTS:
        raise ValueError("Budget total shots differ from the canary cap")
    if isa.get("circuit_protocol", {}).get("bases_order") != list(EXPECTED_BASES):
        raise ValueError("Measurement bases differ from Z/X/Y")

    selected_rows = budget.get("selected_validation_rows", [])
    if len(selected_rows) != EXPECTED_CLASSES or {
        int(item["class_id"]) for item in selected_rows
    } != set(range(EXPECTED_CLASSES)):
        raise ValueError("Expected one selected validation example per class")
    sample_ids = {
        f"val_c{int(item['class_id']):02d}_row{int(item['validation_row_index']):03d}"
        for item in selected_rows
    }

    circuit_ids: set[str] = set()
    basis_counts = {basis: 0 for basis in EXPECTED_BASES}
    circuits = []
    for entry in entries:
        circuit_id = entry.get("circuit_id")
        if not isinstance(circuit_id, str) or circuit_id in circuit_ids:
            raise ValueError("Circuit manifest has missing or duplicate IDs")
        circuit_ids.add(circuit_id)
        if entry.get("sample_id") not in sample_ids:
            raise ValueError(f"Unexpected validation sample in {circuit_id}")
        if entry.get("basis") not in basis_counts:
            raise ValueError(f"Unexpected basis in {circuit_id}")
        basis_counts[entry["basis"]] += 1
        if entry.get("physical_qubits") != EXPECTED_LAYOUT:
            raise ValueError(f"Physical layout mismatch in {circuit_id}")
        if entry.get("unresolved_parameters") != 0:
            raise ValueError(f"Unbound parameters in {circuit_id}")
        if entry.get("all_two_qubit_gates_native_cz") is not True:
            raise ValueError(f"Non-native two-qubit gates in {circuit_id}")
        qpy_path = CANARY_DIR / "compiled_circuits" / entry["qpy_file"]
        if _sha256_file(qpy_path) != entry.get("qpy_sha256"):
            raise ValueError(f"QPY hash mismatch: {entry['qpy_file']}")
        with qpy_path.open("rb") as stream:
            loaded = qpy.load(stream)
        if len(loaded) != 1:
            raise ValueError(f"Expected one circuit in {entry['qpy_file']}")
        circuit = loaded[0]
        if circuit.num_parameters != 0:
            raise ValueError(f"QPY circuit has free parameters: {entry['qpy_file']}")
        if circuit.num_clbits != 8 or circuit.num_qubits != 156:
            raise ValueError(f"Unexpected circuit width: {entry['qpy_file']}")
        if circuit.name != circuit_id:
            raise ValueError(f"QPY circuit name mismatch: {entry['qpy_file']}")
        if circuit.metadata != {
            "sample_id": entry["sample_id"],
            "class_id": entry["class_id"],
            "validation_row_index": entry["validation_row_index"],
            "basis": entry["basis"],
        }:
            raise ValueError(f"QPY metadata mismatch: {entry['qpy_file']}")
        layout = circuit.layout.final_index_layout(filter_ancillas=True)
        if layout != EXPECTED_LAYOUT:
            raise ValueError(f"QPY layout mismatch: {entry['qpy_file']}")
        if [(reg.name, len(reg)) for reg in circuit.cregs] != [("meas", 8)]:
            raise ValueError(f"Unexpected classical register: {entry['qpy_file']}")
        if {
            str(name): int(count) for name, count in circuit.count_ops().items()
        } != entry.get("operation_counts"):
            raise ValueError(f"QPY operation counts mismatch: {entry['qpy_file']}")
        circuits.append(circuit)
    if basis_counts != {"Z": 13, "X": 13, "Y": 13}:
        raise ValueError(f"Expected 13 PUBs per basis, got {basis_counts}")
    if circuit_ids != {
        f"{sample_id}_{basis}" for sample_id in sample_ids for basis in EXPECTED_BASES
    }:
        raise ValueError("PUBs do not cover the 13 selected examples in Z/X/Y")

    mps_path = CANARY_DIR / "Q8_QPU_VS_MPS_FEATURES.csv"
    with mps_path.open(encoding="utf-8", newline="") as stream:
        mps_rows = list(csv.DictReader(stream))
    if len(mps_rows) != EXPECTED_PUBS * 15:
        raise ValueError("MPS comparison table must contain 585 observables")
    if any(row.get("qpu_expectation") for row in mps_rows):
        raise ValueError("MPS comparison table already contains QPU results")

    return {
        "isa": isa,
        "budget": budget,
        "calibration": calibration,
        "entries": entries,
        "circuits": circuits,
        "mps_rows": mps_rows,
        "hashes": {
            "isa_manifest_sha256": _sha256_file(isa_path),
            "budget_sha256": _sha256_file(budget_path),
            "stored_calibration_sha256": _sha256_file(calibration_path),
            "source_model_manifest_sha256": source_model_hash,
            "source_model_state_sha256": state_hash,
            "readout_manifest_sha256": _sha256_file(readout_manifest_path),
            "readout_archive_sha256": readout_hash,
            "feature_manifest_sha256": _sha256_file(feature_manifest_path),
            "feature_archive_sha256": feature_hash,
        },
    }


def _parameter_record(parameter: Any) -> dict[str, Any]:
    return {
        "name": str(parameter.name),
        "value": float(parameter.value),
        "unit": str(parameter.unit),
        "date": str(parameter.date),
    }


def _current_backend_snapshot(backend: Any) -> dict[str, Any]:
    status = backend.status()
    target = backend.target
    properties = backend.properties()
    if target is None or properties is None:
        raise RuntimeError("Current backend Target/calibration is unavailable")
    target_instructions = []
    for index, (operation, qargs) in enumerate(target.instructions):
        props = target.instruction_properties(index)
        target_instructions.append(
            {
                "name": str(operation.name),
                "qubits": None if qargs is None else [int(qubit) for qubit in qargs],
                "duration_seconds": (
                    None if props is None or props.duration is None else float(props.duration)
                ),
                "error": None if props is None or props.error is None else float(props.error),
            }
        )
    coupling = backend.coupling_map
    edges = [] if coupling is None else [
        [int(left), int(right)] for left, right in coupling.get_edges()
    ]
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": {
            "name": str(backend.name),
            "num_qubits": int(backend.num_qubits),
            "operational": bool(status.operational),
            "pending_jobs": int(status.pending_jobs),
            "status_message": str(status.status_msg),
            "calibration_last_update": str(properties.last_update_date),
        },
        "coupling_map": {"directed_edges": edges, "edge_count": len(edges)},
        "target": {
            "operation_names": sorted(str(name) for name in target.operation_names),
            "instructions": target_instructions,
        },
        "calibrations": {
            "qubits": [
                {
                    "qubit": index,
                    "parameters": [
                        _parameter_record(parameter) for parameter in parameters
                    ],
                }
                for index, parameters in enumerate(properties.qubits)
            ],
            "gates": [
                {
                    "gate": str(gate.gate),
                    "qubits": [int(qubit) for qubit in gate.qubits],
                    "parameters": [
                        _parameter_record(parameter) for parameter in gate.parameters
                    ],
                }
                for gate in properties.gates
            ],
        },
        "software": {
            "qiskit": __import__("qiskit").__version__,
            "qiskit_ibm_runtime": __import__("qiskit_ibm_runtime").__version__,
        },
        "secrets_included": False,
        "jobs_submitted_by_snapshot": False,
    }


def _calibration_values(snapshot: dict[str, Any]) -> tuple[dict[int, float], dict[tuple[int, int], float]]:
    readout: dict[int, float] = {}
    for qubit in snapshot["calibrations"]["qubits"]:
        value = next(
            (
                float(item["value"])
                for item in qubit["parameters"]
                if item["name"] == "readout_error"
            ),
            None,
        )
        if value is not None:
            readout[int(qubit["qubit"])] = value
    cz: dict[tuple[int, int], float] = {}
    for instruction in snapshot["target"]["instructions"]:
        if instruction["name"].casefold() == "cz" and instruction["qubits"] is not None:
            if instruction["error"] is not None:
                cz[tuple(instruction["qubits"])] = float(instruction["error"])
    return readout, cz


def _verify_target_compatibility(
    backend: Any, artifacts: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    stored = artifacts["calibration"]
    if backend.name != BACKEND_NAME or not current["backend"]["operational"]:
        raise RuntimeError("ibm_marrakesh is not operational or backend identity changed")
    if current["backend"]["num_qubits"] != 156:
        raise RuntimeError("Backend physical-qubit count changed incompatibly")

    old_target_instructions = {
        (
            item["name"].casefold(),
            None if item["qubits"] is None else tuple(item["qubits"]),
        )
        for item in stored["target"]["instructions"]
    }
    current_target = backend.target
    current_instructions = {
        (
            item["name"].casefold(),
            None if item["qubits"] is None else tuple(item["qubits"]),
        ): item
        for item in current["target"]["instructions"]
    }
    used_gate_errors: dict[tuple[str, tuple[int, ...]], float | None] = {}
    for circuit in artifacts["circuits"]:
        for item in circuit.data:
            name = item.operation.name.casefold()
            if name == "barrier":
                continue
            qargs = tuple(circuit.find_bit(qubit).index for qubit in item.qubits)
            stored_key = (name, qargs)
            if stored_key not in old_target_instructions:
                raise RuntimeError(
                    f"Stored Target does not certify {name} on physical qubits {qargs}"
                )
            if not current_target.instruction_supported(name, qargs):
                raise RuntimeError(
                    f"Current Target no longer supports {name} on {qargs}"
                )
            record = current_instructions.get(stored_key)
            if record is None:
                raise RuntimeError(f"Current Target lacks {name} calibration on {qargs}")
            if name == "cz":
                error = record["error"]
                if error is None or not math.isfinite(error) or not 0 <= error < 1:
                    raise RuntimeError(f"Current CZ calibration is unusable on {qargs}")
                used_gate_errors[(name, qargs)] = float(error)

    stored_readout, _ = _calibration_values(stored)
    current_readout, _ = _calibration_values(current)
    for qubit in EXPECTED_LAYOUT:
        error = current_readout.get(qubit)
        if error is None or not math.isfinite(error) or not 0 <= error < 1:
            raise RuntimeError(f"Current readout calibration is unusable on qubit {qubit}")
        if qubit not in stored_readout:
            raise RuntimeError(f"Stored readout calibration missing for qubit {qubit}")

    old_update = datetime.fromisoformat(
        stored["backend"]["calibration_last_update"].replace("Z", "+00:00")
    )
    new_update = datetime.fromisoformat(
        current["backend"]["calibration_last_update"].replace("Z", "+00:00")
    )
    if new_update < old_update:
        raise RuntimeError("Current calibration predates the stored calibration snapshot")

    current_edges = {
        tuple(sorted(edge)) for edge in current["coupling_map"]["directed_edges"]
    }
    if any(
        tuple(sorted(edge)) not in current_edges
        for edge in zip(EXPECTED_LAYOUT, EXPECTED_LAYOUT[1:])
    ):
        raise RuntimeError("Authorized eight-qubit layout is no longer connected")

    calibration_changes = []
    for qubit in EXPECTED_LAYOUT:
        before = stored_readout[qubit]
        after = current_readout[qubit]
        if before != after:
            calibration_changes.append(
                {"kind": "readout_error", "qubit": qubit, "stored": before, "current": after}
            )
    old_readout_cz = _calibration_values(stored)[1]
    current_cz = _calibration_values(current)[1]
    for name, qargs in used_gate_errors:
        before = old_readout_cz.get(qargs)
        after = current_cz.get(qargs)
        if before is None:
            raise RuntimeError(f"Stored CZ calibration missing for {qargs}")
        if before != after:
            calibration_changes.append(
                {"kind": "cz_error", "qubits": list(qargs), "stored": before, "current": after}
            )
    return {
        "compatible": True,
        "calibration_changed": bool(calibration_changes),
        "calibration_changes_on_used_qubits_or_gates": calibration_changes,
        "current_calibration_last_update": current["backend"][
            "calibration_last_update"
        ],
        "stored_calibration_last_update": stored["backend"][
            "calibration_last_update"
        ],
    }


def _verify_campaign_limits(artifacts: dict[str, Any], backend: Any) -> dict[str, Any]:
    pubs = len(artifacts["entries"])
    total_shots = pubs * SHOTS_PER_PUB
    if pubs != EXPECTED_PUBS or pubs > EXPECTED_PUBS:
        raise ValueError("Submission must contain exactly 39 PUBs")
    if SHOTS_PER_PUB != 128 or total_shots != MAX_TOTAL_SHOTS:
        raise ValueError("Submission exceeds or differs from the 4,992-shot cap")
    if pubs > MAX_JOBS * EXPECTED_PUBS:
        raise ValueError("PUB count exceeds the single-job campaign cap")
    backend_max_circuits = getattr(backend, "max_circuits", None)
    if backend_max_circuits is not None and pubs > int(backend_max_circuits):
        raise ValueError("Backend-advertised circuit/PUB limit is below 39")
    backend_max_shots = getattr(backend, "max_shots", None)
    if backend_max_shots is not None and SHOTS_PER_PUB > int(backend_max_shots):
        raise ValueError("Backend-advertised shot limit is below 128")
    return {
        "pub_count": pubs,
        "shots_per_pub": SHOTS_PER_PUB,
        "total_shots": total_shots,
        "max_jobs": MAX_JOBS,
        "max_pubs_per_job": EXPECTED_PUBS,
        "max_shots_per_pub": SHOTS_PER_PUB,
        "backend_max_circuits_advertised": backend_max_circuits,
        "backend_max_shots_advertised": backend_max_shots,
    }


def _connect_backend() -> Any:
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = get_ibm_quantum_token()
    if not token:
        raise RuntimeError(
            "IBM_QUANTUM_TOKEN is missing from the environment or repository .env"
        )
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
    return backend


def _preflight() -> tuple[dict[str, Any], Any, dict[str, Any], dict[str, Any]]:
    artifacts = _verify_frozen_assets()
    backend = _connect_backend()
    current = _current_backend_snapshot(backend)
    compatibility = _verify_target_compatibility(backend, artifacts, current)
    limits = _verify_campaign_limits(artifacts, backend)
    return artifacts, backend, current, {
        "target_compatibility": compatibility,
        "campaign_limits": limits,
    }


def _write_preflight_report(
    run_id: str,
    run_dir: Path,
    artifacts: dict[str, Any],
    current: dict[str, Any],
    checks: dict[str, Any],
    mode: str,
) -> None:
    report = {
        "run_id": run_id,
        "mode": mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": BACKEND_NAME,
        "instance": INSTANCE_NAME,
        "model_id": MODEL_ID,
        "layout": EXPECTED_LAYOUT,
        "bases": list(EXPECTED_BASES),
        "validation_examples": EXPECTED_CLASSES,
        "circuits": EXPECTED_PUBS,
        "pubs": EXPECTED_PUBS,
        "shots_per_pub": SHOTS_PER_PUB,
        "total_shots": MAX_TOTAL_SHOTS,
        "checks": checks,
        "artifact_hashes": artifacts["hashes"],
        "current_calibration_snapshot_sha256": None,
        "sampler_initialized": False,
        "sampler_run_called": False,
        "jobs_submitted": 0,
    }
    snapshot_path = run_dir / "Q8_MARRAKESH_CALIBRATION_CURRENT.json"
    _write_json_new(snapshot_path, current)
    report["current_calibration_snapshot_sha256"] = _sha256_file(snapshot_path)
    _write_json_new(run_dir / "Q8_EXECUTION_PREFLIGHT.json", report)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--submit", action="store_true")
    parser.add_argument("--authorize-canary", action="store_true")
    parser.add_argument("--authorized-by")
    args = parser.parse_args(argv)
    if args.submit:
        if not args.authorize_canary:
            parser.error("--submit requires --authorize-canary")
        if not args.authorized_by or not args.authorized_by.strip():
            parser.error("--submit requires a non-empty --authorized-by")
    return args


def _append_event(run_dir: Path, payload: dict[str, Any]) -> None:
    event = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **payload}
    _append_jsonl(run_dir / "execution_events.jsonl", event)
    _append_jsonl(run_dir / "submission_ledger.jsonl", event)


def _dispatch_single_job(
    sampler_class: Any,
    backend: Any,
    circuits: list[Any],
    run_dir: Path,
    intent: dict[str, Any],
) -> tuple[Any, str]:
    _append_event(run_dir, {"event": "SUBMISSION_INTENT", **intent})
    try:
        sampler = sampler_class(mode=backend)
    except Exception as exc:
        _append_event(run_dir, {
            "event": "SAMPLER_INITIALIZATION_FAILED",
            "error_type": type(exc).__name__,
            "sampler_run_called": False,
            "retry_permitted": False,
        })
        raise RuntimeError(
            "Sampler initialization failed after the one-job intent was recorded; "
            "no automatic retry is permitted."
        ) from None
    _append_event(run_dir, {
        "event": "SAMPLER_READY",
        "sampler_initialized": True,
        "sampler_run_called": False,
    })
    try:
        job = sampler.run(circuits, shots=SHOTS_PER_PUB)
        job_id = str(job.job_id())
        if not job_id:
            raise RuntimeError("Runtime returned an empty job ID")
    except Exception as exc:
        _append_event(run_dir, {
            "event": "SUBMISSION_UNKNOWN",
            "error_type": type(exc).__name__,
            "sampler_run_called": True,
            "retry_permitted": False,
        })
        raise RuntimeError(
            "Runtime submission response is ambiguous; no automatic retry was made. "
            f"Inspect the ledger at {run_dir} and IBM job history."
        ) from None
    _append_event(run_dir, {
        "event": "JOB_ACCEPTED",
        "job_id": job_id,
        "sampler_run_called": True,
        "retry_permitted": False,
    })
    return job, job_id


def _acquire_one_job_lock(run_id: str) -> Path:
    EXECUTION_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = EXECUTION_DIR / "single_job.lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(
            "The one-job canary lock already exists; refusing any resubmission"
        ) from exc
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(json.dumps({"run_id": run_id, "max_jobs": MAX_JOBS}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return lock_path


def _counts_from_pub_result(pub_result: Any) -> dict[str, int]:
    data = pub_result.data
    registers = list(data.keys())
    if registers != ["meas"]:
        raise ValueError(f"Expected only the 'meas' register, got {registers}")
    counts = data.meas.get_counts()
    return {str(bitstring): int(count) for bitstring, count in counts.items()}


def _expectation_from_counts(
    counts: dict[str, int], logical_qubits: list[int], expected_shots: int
) -> float:
    total = sum(counts.values())
    if total != expected_shots:
        raise ValueError(f"Expected {expected_shots} measured shots, got {total}")
    weighted = 0
    for bitstring, count in counts.items():
        bits = bitstring.replace(" ", "")
        if len(bits) != 8 or set(bits) - {"0", "1"}:
            raise ValueError(f"Unexpected raw count bitstring: {bitstring!r}")
        parity = sum(int(bits[-1 - qubit]) for qubit in logical_qubits)
        weighted += (-1 if parity % 2 else 1) * count
    return weighted / total


def _collect_counts_and_features(
    result: Any, artifacts: dict[str, Any], run_dir: Path
) -> tuple[list[dict[str, Any]], Path]:
    if len(result) != EXPECTED_PUBS:
        raise ValueError(f"Runtime returned {len(result)} PUB results, expected 39")
    counts_dir = run_dir / "QPU_RAW_COUNTS"
    counts_dir.mkdir(exist_ok=False)
    counts_by_circuit: dict[str, dict[str, int]] = {}
    count_files: dict[str, str] = {}
    for index, (pub_result, entry) in enumerate(zip(result, artifacts["entries"])):
        counts = _counts_from_pub_result(pub_result)
        if sum(counts.values()) != SHOTS_PER_PUB:
            raise ValueError(
                f"{entry['circuit_id']} returned {sum(counts.values())} shots, expected 128"
            )
        raw_record = {
            "pub_index": index,
            "circuit_id": entry["circuit_id"],
            "sample_id": entry["sample_id"],
            "class_id": entry["class_id"],
            "basis": entry["basis"],
            "shots_requested": SHOTS_PER_PUB,
            "shots_observed": sum(counts.values()),
            "counts": counts,
            "qpy_sha256": entry["qpy_sha256"],
        }
        counts_path = counts_dir / f"{entry['circuit_id']}.json"
        _write_json_new(counts_path, raw_record)
        counts_by_circuit[entry["circuit_id"]] = counts
        count_files[entry["circuit_id"]] = str(counts_path.relative_to(run_dir))

    output_rows = []
    for row in artifacts["mps_rows"]:
        circuit_id = f"{row['sample_id']}_{row['basis']}"
        counts = counts_by_circuit[circuit_id]
        logical_qubits = [
            int(value.strip().removeprefix("q"))
            for value in row["logical_qubits"].split(",")
        ]
        qpu_expectation = _expectation_from_counts(
            counts, logical_qubits, SHOTS_PER_PUB
        )
        mps_expectation = float(row["mps_expectation_128_shot"])
        updated = dict(row)
        updated["qpu_expectation"] = f"{qpu_expectation:.12g}"
        updated["qpu_minus_mps"] = f"{qpu_expectation - mps_expectation:.12g}"
        updated["absolute_error"] = f"{abs(qpu_expectation - mps_expectation):.12g}"
        updated["qpu_shots"] = str(SHOTS_PER_PUB)
        updated["qpu_counts_file"] = count_files[circuit_id]
        output_rows.append(updated)

    feature_path = run_dir / "Q8_QPU_VS_MPS_FEATURES.csv"
    if not output_rows:
        raise ValueError("No QPU/MPS feature rows were generated")
    with feature_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
        stream.flush()
        os.fsync(stream.fileno())
    return output_rows, feature_path


def _feature_transfer_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = {}
    for basis in (*EXPECTED_BASES, "ALL"):
        selected = rows if basis == "ALL" else [
            row for row in rows if row["basis"] == basis
        ]
        qpu = np.asarray([float(row["qpu_expectation"]) for row in selected])
        mps = np.asarray(
            [float(row["mps_expectation_128_shot"]) for row in selected]
        )
        correlation = (
            None
            if np.std(qpu) == 0 or np.std(mps) == 0
            else float(np.corrcoef(qpu, mps)[0, 1])
        )
        summaries[basis] = {
            "observable_count": len(selected),
            "mean_absolute_difference": float(np.mean(np.abs(qpu - mps))),
            "mean_signed_difference": float(np.mean(qpu - mps)),
            "pearson_correlation": correlation,
        }
    return {
        "interpretation": (
            "Descriptive QPU-versus-MPS feature transfer on the 13-example canary; "
            "not a classification-accuracy or generalization estimate."
        ),
        "by_basis": {basis: summaries[basis] for basis in EXPECTED_BASES},
        "all_bases": summaries["ALL"],
    }


def _write_final_results(
    run_id: str,
    run_dir: Path,
    artifacts: dict[str, Any],
    current: dict[str, Any],
    checks: dict[str, Any],
    job_id: str,
    job_status: str,
    submitted_at: str,
    rows: list[dict[str, Any]],
) -> Path:
    feature_summary = _feature_transfer_summary(rows)
    _write_json_new(run_dir / "Q8_FEATURE_TRANSFER_SUMMARY.json", feature_summary)
    metadata = {
        "run_id": run_id,
        "job_id": job_id,
        "job_status": job_status,
        "backend": BACKEND_NAME,
        "instance": INSTANCE_NAME,
        "submitted_at_utc": submitted_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "pub_count": EXPECTED_PUBS,
        "shots_per_pub": SHOTS_PER_PUB,
        "total_shots": MAX_TOTAL_SHOTS,
        "model_id": MODEL_ID,
        "layout": EXPECTED_LAYOUT,
        "artifact_hashes": artifacts["hashes"],
        "current_calibration_snapshot_sha256": _sha256_file(
            run_dir / "Q8_MARRAKESH_CALIBRATION_CURRENT.json"
        ),
        "checks": checks,
        "feature_rows": len(rows),
        "feature_transfer_summary_file": "Q8_FEATURE_TRANSFER_SUMMARY.json",
        "accuracy_computed": False,
        "test_accessed": False,
        "sampler_run_calls": 1,
        "jobs_submitted": 1,
        "software": current["software"],
    }
    metadata_path = run_dir / "Q8_EXECUTION_METADATA.json"
    _write_json_new(metadata_path, metadata)
    results_path = run_dir / "Q8_PHYSICAL_CANARY_RESULTS.md"
    with results_path.open("x", encoding="utf-8") as stream:
        stream.write(
            "# Q8 physical canary — feature-transfer result\n\n"
            f"- Job ID: `{job_id}`\n"
            f"- Job status at collection: `{job_status}`\n"
            f"- Backend / instance: `{BACKEND_NAME}` / `{INSTANCE_NAME}`\n"
            f"- Submitted: `{submitted_at}`\n"
            f"- PUBs / shots per PUB / total: **39 / 128 / 4,992**\n"
            f"- QPU-vs-MPS observable rows: {len(rows)}\n"
            "- This is a feature-transfer canary, not a classification-validation result. "
            "No accuracy is computed or claimed from 13 examples.\n"
            "- Raw counts are preserved individually under `QPU_RAW_COUNTS/`.\n"
            "- Per-base feature differences/correlations are in "
            "`Q8_FEATURE_TRANSFER_SUMMARY.json`.\n"
            "- Full execution hashes and metadata are in `Q8_EXECUTION_METADATA.json`.\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    return metadata_path


def dry_run() -> Path:
    artifacts, backend, current, checks = _preflight()
    run_id, run_dir = _new_run_directory("dryrun")
    _write_preflight_report(run_id, run_dir, artifacts, current, checks, "DRY_RUN")
    print("DRY-RUN PASSED")
    print(f"Backend/instance: {backend.name}/{INSTANCE_NAME}")
    print(f"PUBs: {EXPECTED_PUBS}; shots/PUB: {SHOTS_PER_PUB}; total: {MAX_TOTAL_SHOTS}")
    print(f"Snapshot and report: {run_dir}")
    print("Sampler initialized: no; SamplerV2.run calls: 0; jobs submitted: 0")
    return run_dir


def submit(authorized_by: str) -> tuple[str, Path]:
    artifacts, backend, current, checks = _preflight()
    run_id, run_dir = _new_run_directory("qpu")
    _write_preflight_report(run_id, run_dir, artifacts, current, checks, "SUBMISSION")
    _write_json_new(run_dir / "Q8_AUTHORIZATION.json", {
        "authorized_by": authorized_by.strip(),
        "authorization_flag": "--authorize-canary",
        "authorized_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "single ibm_marrakesh Q8 feature-transfer canary; 39 PUBs; 4,992 shots",
    })
    _acquire_one_job_lock(run_id)

    submitted_at = datetime.now(timezone.utc).isoformat()
    intent = {
        "event": "SUBMISSION_INTENT",
        "run_id": run_id,
        "authorized_by": authorized_by.strip(),
        "backend": BACKEND_NAME,
        "instance": INSTANCE_NAME,
        "created_at_utc": submitted_at,
        "pub_count": EXPECTED_PUBS,
        "shots_per_pub": SHOTS_PER_PUB,
        "total_shots": MAX_TOTAL_SHOTS,
        "qpy_sha256": [entry["qpy_sha256"] for entry in artifacts["entries"]],
        "artifact_hashes": artifacts["hashes"],
        "sampler_run_called": False,
    }
    intent["run_id"] = run_id
    try:
        from qiskit_ibm_runtime import SamplerV2
    except Exception as exc:
        _append_event(run_dir, {
            "event": "SAMPLER_IMPORT_FAILED",
            "run_id": run_id,
            "error_type": type(exc).__name__,
            "sampler_run_called": False,
            "retry_permitted": False,
        })
        raise RuntimeError(
            "SamplerV2 could not be imported after recording submission intent."
        ) from None
    job, job_id = _dispatch_single_job(
        SamplerV2, backend, artifacts["circuits"], run_dir, intent
    )
    try:
        result = job.result()
    except Exception as exc:
        _append_event(run_dir, {
            "event": "RESULT_COLLECTION_UNAVAILABLE",
            "run_id": run_id,
            "job_id": job_id,
            "error_type": type(exc).__name__,
            "retry_permitted": False,
        })
        raise RuntimeError(
            f"Job {job_id} was accepted, but result collection failed. "
            f"Do not resubmit; inspect {run_dir}."
        ) from exc

    try:
        rows, _ = _collect_counts_and_features(result, artifacts, run_dir)
    except Exception as exc:
        _append_event(run_dir, {
            "event": "RESULT_PROCESSING_FAILED",
            "run_id": run_id,
            "job_id": job_id,
            "error_type": type(exc).__name__,
            "retry_permitted": False,
        })
        raise

    try:
        status = str(job.status())
    except Exception as exc:
        status = "STATUS_UNAVAILABLE"
        _append_event(run_dir, {
            "event": "STATUS_QUERY_FAILED",
            "run_id": run_id,
            "job_id": job_id,
            "error_type": type(exc).__name__,
        })
    _append_event(run_dir, {
        "event": "RESULTS_PERSISTED",
        "run_id": run_id,
        "job_id": job_id,
        "job_status": status,
        "raw_pub_counts": EXPECTED_PUBS,
        "feature_rows": len(rows),
        "retry_permitted": False,
    })
    _write_final_results(
        run_id,
        run_dir,
        artifacts,
        current,
        checks,
        job_id,
        status,
        submitted_at,
        rows,
    )
    return job_id, run_dir


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        dry_run()
        return 0
    job_id, run_dir = submit(args.authorized_by)
    print(f"QPU canary job: {job_id}")
    print(f"Results: {run_dir}")
    print("PUBs: 39; shots/PUB: 128; total shots: 4,992")
    print("No classification accuracy was computed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
