"""Verify Q8/Q16/Q24 MB-RUN transpilation without submitting any QPU jobs."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.qpy import dump as qpy_dump

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qiskit_ibm_runtime import QiskitRuntimeService

from scripts.prepare_mbrun_ibm_pilot import (
    AUDIT_PATH,
    _choose_backend_and_layout,
)
from src.ibm_credentials import get_ibm_quantum_token
from src.infrastructure.mbrun.mbrun_circuit import build_mbrun_circuit
from src.infrastructure.mbrun.scaling_spec import MBRunSpec, READOUT_BASES

OUTPUT_DIR = ROOT / "results" / "hardware_research" / "mbrun" / "preflight"


def _circuit_hash(circuits: list[object]) -> str:
    import io

    buffer = io.BytesIO()
    qpy_dump(circuits, buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def main() -> None:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    backend_record, layout24, ranked_paths = _choose_backend_and_layout(audit)
    token = get_ibm_quantum_token()
    if not token:
        raise RuntimeError("IBM authentication is not configured")
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=token,
    )
    backend = service.backend(backend_record["name"])
    if not getattr(backend.status(), "operational", False):
        raise RuntimeError("Selected IBM backend is not currently operational")

    models = {}
    for q in (8, 16, 24):
        built = build_mbrun_circuit(MBRunSpec(q))
        inputs = np.full(q, 0.11)
        parameters = np.full(len(built.quantum_parameters), 0.17)
        logical = []
        for basis in READOUT_BASES:
            bindings = {
                parameter: float(value)
                for parameter, value in zip(built.input_parameters, inputs)
            }
            bindings.update(
                {
                    parameter: float(value)
                    for parameter, value in zip(
                        built.quantum_parameters, parameters
                    )
                }
            )
            logical.append(
                built.measured_circuits[basis].assign_parameters(
                    bindings, inplace=False
                )
            )
        compiled = transpile(
            logical,
            backend=backend,
            initial_layout=layout24[:q],
            optimization_level=1,
            seed_transpiler=42,
        )
        basis_rows = []
        for basis, circuit in zip(READOUT_BASES, compiled):
            gate_counts = {
                name: int(count) for name, count in circuit.count_ops().items()
            }
            two_qubit_depth = circuit.depth(
                filter_function=lambda item: item.operation.num_qubits == 2
            )
            swaps = gate_counts.get("swap", 0)
            if swaps:
                raise RuntimeError(f"Q{q} {basis}-basis circuit introduced SWAPs")
            basis_rows.append(
                {
                    "basis": basis,
                    "depth": int(circuit.depth()),
                    "two_qubit_depth": int(two_qubit_depth),
                    "gate_counts": gate_counts,
                    "swap_count": swaps,
                    "compiled_circuit_qubits": circuit.num_qubits,
                    "compiled_circuit_clbits": circuit.num_clbits,
                }
            )
        models[f"q{q}"] = {
            "logical_qubits": q,
            "logical_parameters": len(built.quantum_parameters),
            "layout": layout24[:q],
            "logical_qpy_sha256": _circuit_hash(logical),
            "isa_qpy_sha256": _circuit_hash(compiled),
            "bases": basis_rows,
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = OUTPUT_DIR / f"transpile_probe_{timestamp}.json"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "structural transpilation probe only; parameters are dummy and not a frozen model",
        "backend": backend_record["name"],
        "backend_calibration_snapshot": backend_record["calibration"].get(
            "last_update_date"
        ),
        "ranked_layout_candidates": ranked_paths,
        "native_target_instructions": sorted(
            str(name) for name in backend.target.operation_names
        ),
        "models": models,
        "test_accessed": False,
        "qpu_jobs_submitted": False,
        "qpu_runtime_consumed": False,
        "note": "The QPY hashes identify probe circuits only; final QPY requires trained, validation-selected, frozen checkpoints.",
    }
    temporary = output_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    print(
        json.dumps(
            {
                "report": str(output_path),
                "backend": backend_record["name"],
                "sizes": [8, 16, 24],
                "qpu_jobs_submitted": False,
                "qpu_runtime_consumed": False,
                "test_accessed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
