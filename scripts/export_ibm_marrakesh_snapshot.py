"""Export a sanitized IBM Marrakesh backend Target/calibration snapshot locally.

Run with the user's authorized IBM environment, for example:
    .venv-qnim-ibm-pilot\\Scripts\\python.exe scripts\\export_ibm_marrakesh_snapshot.py

This metadata-only script does not construct circuits or submit jobs.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import qiskit
import qiskit_ibm_runtime
from qiskit_ibm_runtime import QiskitRuntimeService

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ibm_credentials import get_ibm_quantum_token

OUTPUT_PATH = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "q8_diagnostic_v1"
    / "ibm_marrakesh_snapshot.json"
)


def _create_runtime_service() -> QiskitRuntimeService:
    token = get_ibm_quantum_token()
    if not token:
        raise RuntimeError(
            "IBM_QUANTUM_TOKEN is missing from the environment or repository .env"
        )
    try:
        return QiskitRuntimeService(
            channel="ibm_quantum_platform",
            token=token,
        )
    finally:
        del token


def _calibration_parameter(parameter: Any) -> dict[str, Any]:
    return {
        "name": str(parameter.name),
        "value": float(parameter.value),
        "unit": str(parameter.unit),
        "date": str(parameter.date),
    }


def _snapshot_payload(backend: Any) -> dict[str, Any]:
    status = backend.status()
    target = backend.target
    properties = backend.properties()
    if target is None:
        raise RuntimeError("Backend did not provide a Target")
    if properties is None:
        raise RuntimeError("Backend calibration properties are unavailable")

    target_instructions = []
    for index, (operation, qargs) in enumerate(target.instructions):
        instruction_properties = target.instruction_properties(index)
        target_instructions.append(
            {
                "name": str(operation.name),
                "qubits": None if qargs is None else [int(qubit) for qubit in qargs],
                "duration_seconds": (
                    None
                    if instruction_properties is None
                    or instruction_properties.duration is None
                    else float(instruction_properties.duration)
                ),
                "error": (
                    None
                    if instruction_properties is None
                    or instruction_properties.error is None
                    else float(instruction_properties.error)
                ),
            }
        )

    coupling_map = backend.coupling_map
    coupling_edges = (
        []
        if coupling_map is None
        else [[int(left), int(right)] for left, right in coupling_map.get_edges()]
    )
    qubit_calibrations = [
        {
            "qubit": qubit_index,
            "parameters": [
                _calibration_parameter(parameter) for parameter in parameters
            ],
        }
        for qubit_index, parameters in enumerate(properties.qubits)
    ]
    gate_calibrations = [
        {
            "gate": str(gate.gate),
            "qubits": [int(qubit) for qubit in gate.qubits],
            "parameters": [
                _calibration_parameter(parameter) for parameter in gate.parameters
            ],
        }
        for gate in properties.gates
    ]
    snapshot = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": {
            "name": str(backend.name),
            "num_qubits": int(backend.num_qubits),
            "operational": bool(status.operational),
            "pending_jobs": int(status.pending_jobs),
            "status_message": str(status.status_msg),
            "calibration_last_update": str(properties.last_update_date),
        },
        "software": {
            "qiskit": qiskit.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
        },
        "coupling_map": {
            "directed_edges": coupling_edges,
            "edge_count": len(coupling_edges),
        },
        "target": {
            "operation_names": sorted(str(name) for name in target.operation_names),
            "instructions": target_instructions,
        },
        "calibrations": {
            "qubits": qubit_calibrations,
            "gates": gate_calibrations,
            "cz_gates": [
                gate
                for gate in gate_calibrations
                if gate["gate"].casefold() == "cz"
            ],
        },
        "secrets_included": False,
        "sampler_initialized": False,
        "jobs_submitted": False,
    }
    return snapshot


def _write_snapshot(snapshot: dict[str, Any], output_path: Path) -> Path:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return output_path


def export_snapshot() -> Path:
    service = _create_runtime_service()
    backend = service.backend("ibm_marrakesh")
    return _write_snapshot(_snapshot_payload(backend), OUTPUT_PATH)


if __name__ == "__main__":
    print(f"Sanitized metadata snapshot saved to {export_snapshot()}")
