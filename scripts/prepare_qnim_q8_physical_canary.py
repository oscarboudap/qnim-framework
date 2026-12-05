"""Compile the frozen Q8 canary against the current Marrakesh Target.

This preparation-only script never initializes a Sampler or submits jobs.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Operator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.export_ibm_marrakesh_snapshot import (  # noqa: E402
    _calibration_parameter,
    _create_runtime_service,
)

BASE_DIR = ROOT / "results" / "hardware_research" / "qnim_v2_real_qpu"
OUTPUT_DIR = BASE_DIR / "q8_first_physical_canary"
MODEL_DIR = BASE_DIR / "q8_first_hardware"
RECOVERY_DIR = BASE_DIR / "q8_readout_recovery_v1"
N_QUBITS = 8
SHOTS = 128
EXPECTED_CLASSES = 13
LAYOUT_SEED = 20261127
READOUT_BASES = ("Z", "X", "Y")


def _file_sha256(path: Path) -> str:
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


def _error_penalty(value: float | None) -> float:
    if value is None or not math.isfinite(value) or value < 0.0 or value >= 1.0:
        return math.inf
    return -math.log1p(-value)


def rank_calibrated_layouts(
    coupling_edges: list[tuple[int, int]],
    readout_errors: dict[int, float],
    cz_errors: dict[tuple[int, int], float],
    sx_errors: dict[int, float],
    n_qubits: int = N_QUBITS,
) -> list[dict[str, Any]]:
    """Rank connected linear layouts with a calibration-weighted error proxy."""
    graph: dict[int, set[int]] = defaultdict(set)
    for left, right in coupling_edges:
        graph[left].add(right)
        graph[right].add(left)

    paths: set[tuple[int, ...]] = set()

    def extend(path: list[int]) -> None:
        if len(path) == n_qubits:
            candidate = tuple(path)
            paths.add(min(candidate, candidate[::-1]))
            return
        for neighbor in graph[path[-1]]:
            if neighbor not in path:
                extend(path + [neighbor])

    for start in graph:
        extend([start])

    ranked = []
    for layout in paths:
        edges = [tuple(sorted(pair)) for pair in zip(layout, layout[1:])]
        readout = [readout_errors.get(qubit) for qubit in layout]
        cz = [cz_errors.get(edge) for edge in edges]
        sx = [sx_errors.get(qubit) for qubit in layout]
        readout_component = 3.0 * sum(_error_penalty(error) for error in readout)
        cz_component = 9.0 * sum(_error_penalty(error) for error in cz)
        sx_component = 16.0 * sum(_error_penalty(error) for error in sx)
        score = readout_component + cz_component + sx_component
        if not math.isfinite(score):
            continue
        ranked.append(
            {
                "layout": list(layout),
                "score": score,
                "score_components": {
                    "readout_weighted": readout_component,
                    "cz_weighted": cz_component,
                    "sx_weighted": sx_component,
                },
                "readout_error_sum": sum(readout),
                "cz_error_sum_per_path": sum(cz),
                "sx_error_sum": sum(sx),
            }
        )
    ranked.sort(key=lambda result: (result["score"], result["layout"]))
    return ranked


def _current_target_snapshot(backend: Any) -> dict[str, Any]:
    status = backend.status()
    target = backend.target
    properties = backend.properties()
    if target is None or properties is None:
        raise RuntimeError("Marrakesh did not provide Target and calibration properties")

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
        "coupling_map": {
            "directed_edges": coupling_edges,
            "edge_count": len(coupling_edges),
        },
        "target": {
            "operation_names": sorted(
                str(name) for name in target.operation_names
            ),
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
        "software": {
            "qiskit": __import__("qiskit").__version__,
            "qiskit_ibm_runtime": __import__("qiskit_ibm_runtime").__version__,
        },
        "secrets_included": False,
        "sampler_initialized": False,
        "jobs_submitted": False,
    }


def _load_frozen_assets() -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    list[dict[str, Any]],
]:
    readout_manifest = json.loads(
        (RECOVERY_DIR / "Q8_READOUT_MANIFEST.json").read_text(encoding="utf-8")
    )
    feature_manifest = json.loads(
        (RECOVERY_DIR / "Q8_FEATURE_MANIFEST.json").read_text(encoding="utf-8")
    )
    source_manifest_path = MODEL_DIR / "Q8_MODEL_MANIFEST.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if readout_manifest["frozen_source_model_id"] != "QNIM_Q8_HW_V1":
        raise ValueError("Unexpected frozen source model")
    if readout_manifest["frozen_source_model_modified"]:
        raise ValueError("Recovery run reports a modified frozen model")
    state_path = MODEL_DIR / source_manifest["model_state_file"]
    if _file_sha256(state_path) != source_manifest["model_state_sha256"]:
        raise ValueError("Frozen model-state file hash mismatch")
    if (
        readout_manifest["frozen_source_model_state_sha256"]
        != source_manifest["model_state_sha256"]
    ):
        raise ValueError("Recovery manifest does not reference this frozen model")
    with np.load(state_path, allow_pickle=False) as archive:
        state = {key: archive[key] for key in archive.files}
    for name, expected in source_manifest["component_sha256"].items():
        if _array_sha256(state[name]) != expected:
            raise ValueError(f"Frozen model component hash mismatch: {name}")
    if (
        _array_sha256(state["theta"])
        != readout_manifest["theta_variants"]["trained"]["theta_sha256"]
    ):
        raise ValueError("Trained theta is not the selected recovery theta")

    feature_path = RECOVERY_DIR / feature_manifest["feature_archive"]["file"]
    if _file_sha256(feature_path) != feature_manifest["feature_archive"]["sha256"]:
        raise ValueError("Recovery feature archive hash mismatch")
    with np.load(feature_path, allow_pickle=False) as archive:
        features = {key: archive[key] for key in archive.files}
    for name, expected in feature_manifest["feature_archive"]["array_sha256"].items():
        if _array_sha256(features[name]) != expected:
            raise ValueError(f"Recovery feature-array hash mismatch: {name}")

    readout_path = RECOVERY_DIR / readout_manifest["readout_states"]["file"]
    if _file_sha256(readout_path) != readout_manifest["readout_states"]["sha256"]:
        raise ValueError("New readout archive hash mismatch")
    with np.load(readout_path, allow_pickle=False) as archive:
        readout = {key: archive[key] for key in archive.files}
    if readout["trained_coefs_0"].shape != (45, 6):
        raise ValueError("Unexpected fitted readout input/hidden dimensions")
    if readout["trained_coefs_1"].shape != (6, EXPECTED_CLASSES):
        raise ValueError("Unexpected fitted readout output dimensions")

    budget_path = OUTPUT_DIR / "Q8_PHYSICAL_CANARY_BUDGET.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    selected = budget["selected_validation_rows"]
    labels = features["y_validation"]
    if len(selected) != EXPECTED_CLASSES:
        raise ValueError("Expected one selected validation example per class")
    if any(
        int(labels[item["validation_row_index"]]) != item["class_id"]
        for item in selected
    ):
        raise ValueError("Canary selection no longer matches validation labels")
    if not np.array_equal(
        np.bincount(
            [int(labels[item["validation_row_index"]]) for item in selected],
            minlength=EXPECTED_CLASSES,
        ),
        np.ones(EXPECTED_CLASSES, dtype=np.int64),
    ):
        raise ValueError("Canary selection is not one example per class")
    return source_manifest, readout_manifest, state, features, selected


def _layout_calibration_data(
    backend: Any,
) -> tuple[list[tuple[int, int]], dict[int, float], dict[tuple[int, int], float], dict[int, float]]:
    properties = backend.properties()
    target = backend.target
    if properties is None or target is None:
        raise RuntimeError("Current calibration or Target properties are unavailable")
    readout_errors = {}
    for qubit_index, parameters in enumerate(properties.qubits):
        value = next(
            (
                float(parameter.value)
                for parameter in parameters
                if parameter.name == "readout_error"
            ),
            None,
        )
        if value is not None:
            readout_errors[qubit_index] = value
    cz_entries: dict[tuple[int, int], list[float]] = defaultdict(list)
    sx_errors = {}
    for index, (operation, qargs) in enumerate(target.instructions):
        if qargs is None:
            continue
        props = target.instruction_properties(index)
        if props is None or props.error is None:
            continue
        qubits = tuple(int(qubit) for qubit in qargs)
        if operation.name.casefold() == "cz" and len(qubits) == 2:
            cz_entries[tuple(sorted(qubits))].append(float(props.error))
        elif operation.name.casefold() == "sx" and len(qubits) == 1:
            sx_errors[qubits[0]] = float(props.error)
    cz_errors = {
        edge: min(errors) for edge, errors in cz_entries.items() if errors
    }
    coupling_map = backend.coupling_map
    if coupling_map is None:
        raise RuntimeError("Backend did not provide a coupling map")
    edges = [(int(left), int(right)) for left, right in coupling_map.get_edges()]
    return edges, readout_errors, cz_errors, sx_errors


def _build_q8_reupload_circuit() -> tuple[
    QuantumCircuit, list[Any], list[Any]
]:
    inputs = ParameterVector("x", N_QUBITS)
    weights = ParameterVector("theta", 48)
    circuit = QuantumCircuit(N_QUBITS)
    weight_index = 0
    for _ in range(3):
        for qubit in range(N_QUBITS):
            circuit.ry(inputs[qubit], qubit)
            circuit.rz(inputs[qubit], qubit)
        for qubit in range(N_QUBITS):
            circuit.ry(weights[weight_index], qubit)
            circuit.rz(weights[weight_index + 1], qubit)
            weight_index += 2
        for start in (0, 1):
            for left in range(start, N_QUBITS - 1, 2):
                circuit.cx(left, left + 1)
    return circuit, list(inputs), list(weights)


def _bound_measurement_circuits(
    angles: np.ndarray,
    theta: np.ndarray,
    selected: list[dict[str, Any]],
    labels: np.ndarray,
) -> tuple[list[QuantumCircuit], list[dict[str, Any]]]:
    state_circuit, inputs, weights = _build_q8_reupload_circuit()
    if len(inputs) != N_QUBITS or len(weights) != 48:
        raise RuntimeError("Frozen circuit parameter counts do not match Q8")
    circuits = []
    metadata = []
    for item in selected:
        row_index = int(item["validation_row_index"])
        class_id = int(item["class_id"])
        if int(labels[row_index]) != class_id:
            raise ValueError("Validation selection/label mismatch")
        input_values = angles[row_index]
        for basis in READOUT_BASES:
            measured = state_circuit.copy()
            if basis == "X":
                for qubit in range(N_QUBITS):
                    measured.h(qubit)
            elif basis == "Y":
                for qubit in range(N_QUBITS):
                    measured.sdg(qubit)
                    measured.h(qubit)
            measured.measure_all()
            bindings = {
                parameter: float(value)
                for parameter, value in zip(inputs, input_values)
            }
            bindings.update(
                {
                    parameter: float(value)
                    for parameter, value in zip(weights, theta)
                }
            )
            bound = measured.assign_parameters(bindings, inplace=False)
            if bound.num_parameters:
                raise RuntimeError("Bound logical circuit retains free parameters")
            sample_id = (
                f"val_c{class_id:02d}_row{row_index:03d}"
            )
            circuit_id = f"{sample_id}_{basis}"
            bound.name = circuit_id
            bound.metadata = {
                "sample_id": sample_id,
                "class_id": class_id,
                "validation_row_index": row_index,
                "basis": basis,
            }
            circuits.append(bound)
            metadata.append(
                {
                    "circuit_id": circuit_id,
                    "sample_id": sample_id,
                    "class_id": class_id,
                    "validation_row_index": row_index,
                    "basis": basis,
                }
            )
    if len(circuits) != len(selected) * len(READOUT_BASES):
        raise RuntimeError("Measurement circuit count does not match the examples")
    return circuits, metadata


def _logicalized_compiled_circuit(
    circuit: QuantumCircuit,
    logical_to_physical: list[int],
) -> QuantumCircuit:
    if len(logical_to_physical) != N_QUBITS:
        raise RuntimeError("Unexpected logical-to-physical layout size")
    physical_to_logical = {
        physical: logical for logical, physical in enumerate(logical_to_physical)
    }
    logical = QuantumCircuit(N_QUBITS, circuit.num_clbits)
    logical.global_phase = circuit.global_phase
    for item in circuit.data:
        if item.operation.name == "barrier":
            continue
        qargs = []
        for qubit in item.qubits:
            physical = circuit.find_bit(qubit).index
            if physical not in physical_to_logical:
                raise RuntimeError(
                    f"Compiled operation uses unmapped physical qubit {physical}"
                )
            qargs.append(logical.qubits[physical_to_logical[physical]])
        cargs = [
            logical.clbits[circuit.find_bit(clbit).index] for clbit in item.clbits
        ]
        logical.append(item.operation, qargs, cargs)
    return logical


def _save_qpy(circuit: QuantumCircuit, path: Path) -> None:
    with path.open("wb") as stream:
        qpy.dump(circuit, stream)


def prepare_canary() -> Path:
    (
        source_manifest,
        readout_manifest,
        state,
        features,
        selected,
    ) = _load_frozen_assets()
    angles = features["X_validation_angles"]
    labels = features["y_validation"]
    mps_features = features["quantum_validation_trained_theta"]
    if angles.shape != (650, N_QUBITS) or mps_features.shape != (650, 45):
        raise ValueError("Unexpected frozen validation feature dimensions")

    service = _create_runtime_service()
    backend = service.backend("ibm_marrakesh")
    if str(backend.name) != "ibm_marrakesh":
        raise RuntimeError("Connected backend is not ibm_marrakesh")
    current_status = backend.status()
    if not current_status.operational:
        raise RuntimeError("ibm_marrakesh is not operational")
    current_snapshot = _current_target_snapshot(backend)
    if not current_snapshot["backend"]["operational"]:
        raise RuntimeError("Current Marrakesh snapshot is not operational")

    edges, readout_errors, cz_errors, sx_errors = _layout_calibration_data(backend)
    ranked_layouts = rank_calibrated_layouts(
        edges, readout_errors, cz_errors, sx_errors
    )
    if not ranked_layouts:
        raise RuntimeError("No fully calibrated connected eight-qubit layout found")
    selected_layout = ranked_layouts[0]["layout"]
    if len(selected_layout) != N_QUBITS:
        raise RuntimeError("Layout selection returned a non-Q8 path")

    logical_circuits, circuit_metadata = _bound_measurement_circuits(
        angles, state["theta"], selected, labels
    )
    compiled_circuits = transpile(
        logical_circuits,
        backend=backend,
        initial_layout=selected_layout,
        optimization_level=3,
        seed_transpiler=LAYOUT_SEED,
        approximation_degree=1.0,
    )
    if len(compiled_circuits) != len(logical_circuits):
        raise RuntimeError("Transpiler returned an unexpected circuit count")

    target_names = set(backend.target.operation_names)
    compiled_entries = []
    total_cz = 0
    total_one_qubit = 0
    total_depth = 0
    equivalence_checks = []
    expected_physical_set = set(selected_layout)

    for index, (logical, compiled, info) in enumerate(
        zip(logical_circuits, compiled_circuits, circuit_metadata)
    ):
        if compiled.num_parameters:
            raise RuntimeError(f"{info['circuit_id']} retains free parameters")
        if compiled.layout is None:
            raise RuntimeError(f"{info['circuit_id']} has no transpiler layout")
        final_layout = [
            int(value)
            for value in compiled.layout.final_index_layout(filter_ancillas=True)
        ]
        if final_layout != selected_layout:
            raise RuntimeError(
                f"{info['circuit_id']} changed physical layout during routing"
            )
        operation_counts = {
            str(name): int(count) for name, count in compiled.count_ops().items()
        }
        unknown = set(operation_counts) - target_names - {"barrier"}
        if unknown:
            raise RuntimeError(
                f"{info['circuit_id']} has instructions outside Target: {sorted(unknown)}"
            )
        two_qubit_names = {
            item.operation.name
            for item in compiled.data
            if item.operation.num_qubits == 2
        }
        if two_qubit_names - {"cz"}:
            raise RuntimeError(
                f"{info['circuit_id']} has non-CZ two-qubit gates: {two_qubit_names}"
            )
        measurement_map = []
        used_physical = set()
        for item in compiled.data:
            if item.operation.name != "measure":
                continue
            physical = compiled.find_bit(item.qubits[0]).index
            classical = compiled.find_bit(item.clbits[0]).index
            used_physical.add(physical)
            logical_qubit = selected_layout.index(physical)
            measurement_map.append(
                {
                    "logical_qubit": logical_qubit,
                    "physical_qubit": physical,
                    "classical_bit": classical,
                }
            )
        measurement_map.sort(key=lambda entry: entry["logical_qubit"])
        if len(measurement_map) != N_QUBITS or any(
            entry["logical_qubit"] != entry["classical_bit"]
            for entry in measurement_map
        ):
            raise RuntimeError(
                f"{info['circuit_id']} measurement/classical mapping changed"
            )
        if used_physical != expected_physical_set:
            raise RuntimeError(f"{info['circuit_id']} measured unexpected physical qubits")

        if info["basis"] in READOUT_BASES and index < len(READOUT_BASES):
            logicalized = _logicalized_compiled_circuit(compiled, final_layout)
            logical_unitary = Operator(
                logical.remove_final_measurements(inplace=False)
            )
            compiled_unitary = Operator(
                logicalized.remove_final_measurements(inplace=False)
            )
            if not logical_unitary.equiv(compiled_unitary):
                raise RuntimeError(
                    f"Logical/ISA unitary equivalence failed for {info['basis']}"
                )
            equivalence_checks.append(
                {
                    "circuit_id": info["circuit_id"],
                    "basis": info["basis"],
                    "equivalent_up_to_global_phase": True,
                }
            )

        qpy_name = f"{info['circuit_id']}.qpy"
        qpy_path = OUTPUT_DIR / "compiled_circuits" / qpy_name
        _save_qpy(compiled, qpy_path)
        qpy_hash = _file_sha256(qpy_path)
        cz_count = operation_counts.get("cz", 0)
        one_qubit_count = sum(
            count
            for name, count in operation_counts.items()
            if name not in {"measure", "cz", "barrier"}
        )
        total_cz += cz_count
        total_one_qubit += one_qubit_count
        total_depth += int(compiled.depth())
        compiled_entries.append(
            {
                **info,
                "qpy_file": qpy_name,
                "qpy_sha256": qpy_hash,
                "num_qubits_in_isa_circuit": int(compiled.num_qubits),
                "num_classical_bits": int(compiled.num_clbits),
                "unresolved_parameters": int(compiled.num_parameters),
                "depth": int(compiled.depth()),
                "operation_counts": operation_counts,
                "physical_qubits": selected_layout,
                "logical_to_physical": final_layout,
                "measurement_map": measurement_map,
                "two_qubit_gate_names": sorted(two_qubit_names),
                "all_two_qubit_gates_native_cz": two_qubit_names <= {"cz"},
            }
        )

    if len(equivalence_checks) != 3:
        raise RuntimeError("Expected exact equivalence checks for Z/X/Y")

    calibration_output = OUTPUT_DIR / "Q8_MARRAKESH_CALIBRATION.json"
    previous_calibration = json.loads(
        calibration_output.read_text(encoding="utf-8")
    )
    if previous_calibration.get("status") != "BLOCKED_NO_CURRENT_SNAPSHOT":
        raise FileExistsError(
            "Refusing to overwrite an existing non-blocked calibration record"
        )
    blocked_archive = OUTPUT_DIR / "Q8_MARRAKESH_CALIBRATION_BLOCKED.json"
    if blocked_archive.exists():
        raise FileExistsError(f"Refusing to overwrite {blocked_archive}")
    calibration_output.replace(blocked_archive)
    with calibration_output.open("x", encoding="utf-8") as stream:
        json.dump(current_snapshot, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")

    compiled_dir = OUTPUT_DIR / "compiled_circuits"
    blocker = compiled_dir / "ISA_TRANSPILE_BLOCKED.md"
    if blocker.exists():
        blocker.unlink()

    source_state_hashes = {
        "frozen_model_state_sha256": source_manifest["model_state_sha256"],
        "trained_theta_sha256": readout_manifest["theta_variants"]["trained"][
            "theta_sha256"
        ],
        "pca_mean_sha256": source_manifest["component_sha256"]["pca_mean"],
        "pca_components_sha256": source_manifest["component_sha256"][
            "pca_components"
        ],
        "scaler_mean_sha256": source_manifest["component_sha256"]["scaler_mean"],
        "scaler_scale_sha256": source_manifest["component_sha256"]["scaler_scale"],
        "new_readout_archive_sha256": readout_manifest["readout_states"]["sha256"],
        "feature_archive_sha256": _file_sha256(
            RECOVERY_DIR / "Q8_FEATURES.npz"
        ),
    }
    manifest = {
        "experiment_id": "QNIM_Q8_REAL_HARDWARE_CANARY",
        "model_id": "QNIM_Q8_HW_V1_TRAINED_THETA_NEW_READOUT",
        "model_components": source_state_hashes,
        "backend": {
            "name": current_snapshot["backend"]["name"],
            "operational": current_snapshot["backend"]["operational"],
            "pending_jobs": current_snapshot["backend"]["pending_jobs"],
            "status_message": current_snapshot["backend"]["status_message"],
            "calibration_last_update": current_snapshot["backend"][
                "calibration_last_update"
            ],
            "snapshot_captured_at_utc": current_snapshot["captured_at_utc"],
            "physical_qubits_total": current_snapshot["backend"]["num_qubits"],
            "target_operations": current_snapshot["target"]["operation_names"],
        },
        "layout_selection": {
            "logical_qubits": N_QUBITS,
            "selected_initial_layout": selected_layout,
            "selected_final_layout": selected_layout,
            "candidate_connected_paths": len(ranked_layouts),
            "score_method": (
                "Weighted negative-log calibration error proxy over 3 readouts "
                "per qubit, 9 CZ uses per chain edge across Z/X/Y, and an "
                "approximate 16 SX uses per qubit across the three bases. "
                "Ranking proxy only; not a circuit-fidelity estimate."
            ),
            "top_candidates": ranked_layouts[:10],
        },
        "circuit_protocol": {
            "circuits": len(compiled_entries),
            "examples": EXPECTED_CLASSES,
            "examples_per_class": 1,
            "bases_order": list(READOUT_BASES),
            "shots_per_circuit": SHOTS,
            "total_shots": len(compiled_entries) * SHOTS,
            "feature_order_per_basis": [
                "single-qubit expectations q0..q7",
                "adjacent-pair expectations (q0,q1)..(q6,q7)",
            ],
            "measurement_map": "logical q[i] -> classical c[i]; c[0] is rightmost in count strings",
            "local_mps_source": "stored 128-shot Aer/MPS features from Q8_FEATURES.npz",
        },
        "transpilation": {
            "completed": True,
            "optimization_level": 3,
            "approximation_degree": 1.0,
            "target_native_two_qubit_gate": "cz",
            "logical_isa_equivalence_checks": equivalence_checks,
            "compiled_circuits": compiled_entries,
            "aggregate_cz_gates": total_cz,
            "aggregate_one_qubit_gates": total_one_qubit,
            "aggregate_depth_sum_across_39_circuits": total_depth,
            "no_unresolved_parameters": all(
                item["unresolved_parameters"] == 0 for item in compiled_entries
            ),
        },
        "budget": {
            "total_shots": len(compiled_entries) * SHOTS,
            "estimated_cost": None,
            "account_quota_remaining": None,
            "duration_estimate": None,
            "limitations": (
                "IBM account quota, billing/resource units, and QPU runtime are "
                "not established by metadata or transpilation."
            ),
        },
        "authorization": {
            "sampler_initialized": False,
            "sampler_run_called": False,
            "jobs_submitted": False,
            "explicit_execution_authorization_received": False,
        },
    }
    manifest_path = OUTPUT_DIR / "Q8_ISA_CIRCUIT_MANIFEST.json"
    prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if prior_manifest.get("status") != (
        "BLOCKED_NOT_TRANSPILABLE_WITHOUT_CURRENT_BACKEND_TARGET"
    ):
        raise FileExistsError("Refusing to overwrite a non-blocked ISA manifest")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    budget_path = OUTPUT_DIR / "Q8_PHYSICAL_CANARY_BUDGET.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    budget.update(
        {
            "status": "PREPARED_AWAITING_EXPLICIT_EXECUTION_AUTHORIZATION",
            "backend": current_snapshot["backend"],
            "calibration_snapshot_captured_at_utc": current_snapshot[
                "captured_at_utc"
            ],
            "calibration_last_update": current_snapshot["backend"][
                "calibration_last_update"
            ],
            "initial_layout": selected_layout,
            "total_transpiled_cz_gates": total_cz,
            "total_transpiled_one_qubit_gates": total_one_qubit,
            "aggregate_depth_sum_across_39_circuits": total_depth,
            "account_quota_remaining": None,
            "estimated_runtime_or_cost": None,
            "jobs_submitted": 0,
        }
    )
    budget_path.write_text(
        json.dumps(budget, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    readout_values = [
        value
        for parameters in current_snapshot["calibrations"]["qubits"]
        for value in parameters["parameters"]
        if value["name"] == "readout_error"
    ]
    cz_values = [
        value
        for gate in current_snapshot["calibrations"]["cz_gates"]
        for value in gate["parameters"]
        if value["name"] == "gate_error"
    ]
    readout_errors_all = [value["value"] for value in readout_values]
    cz_errors_all = [value["value"] for value in cz_values]
    report = f"""# Q8 physical canary preflight — awaiting explicit authorization

## Frozen model

- Variant: `QNIM_Q8_HW_V1`, trained theta + newly fitted readout from `q8_readout_recovery_v1`.
- Frozen model-state SHA-256: `{source_state_hashes['frozen_model_state_sha256']}`.
- Trained theta SHA-256: `{source_state_hashes['trained_theta_sha256']}`.
- New readout archive SHA-256: `{source_state_hashes['new_readout_archive_sha256']}`.
- PCA/StandardScaler component hashes are listed in `Q8_ISA_CIRCUIT_MANIFEST.json`; the model state was verified against its frozen manifest.
- Readout features: bases Z/X/Y; 15 observables per basis in the stored q0..q7 then adjacent-pair order.
- Validation subset: exactly one existing validation row per class; row mapping is in `Q8_PHYSICAL_CANARY_BUDGET.json`. No TEST data was loaded.

## Current IBM Marrakesh metadata

- Backend: `{current_snapshot['backend']['name']}`; operational `{current_snapshot['backend']['operational']}`; status `{current_snapshot['backend']['status_message']}`; pending jobs `{current_snapshot['backend']['pending_jobs']}`.
- Physical qubits: {current_snapshot['backend']['num_qubits']}; native entangler: `cz`.
- Snapshot captured UTC: `{current_snapshot['captured_at_utc']}`; calibration last updated: `{current_snapshot['backend']['calibration_last_update']}`.
- Readout error range across {len(readout_errors_all)} qubits: min {min(readout_errors_all):.6g}, median {statistics.median(readout_errors_all):.6g}, max {max(readout_errors_all):.6g}.
- CZ gate-error range across {len(cz_errors_all)} directed target entries: min {min(cz_errors_all):.6g}, median {statistics.median(cz_errors_all):.6g}, max {max(cz_errors_all):.6g}.
- Full sanitized Target, coupling map, instruction properties, readout/CZ errors, T1/T2 and durations: `Q8_MARRAKESH_CALIBRATION.json`.

## Layout and transpilation

- Selected calibration-ranked connected layout: `{selected_layout}` (logical q0..q7 in order).
- Candidate paths ranked: {len(ranked_layouts)}. Ranking uses current readout, CZ and SX errors with a stated weighted proxy; it is not a predicted fidelity.
- Transpiled circuits: {len(compiled_entries)} ISA circuits; all parameter-free; all two-qubit gates are native CZ.
- Total CZ gates: {total_cz}; one-qubit gates: {total_one_qubit}; summed transpiled depth over all circuits: {total_depth}.
- Equivalence: exact unitary equivalence up to global phase checked for one bound circuit in each basis, with the selected physical layout mapped back to logical wires.
- Each circuit's QPY hash, gate counts, depth, measurement map, and physical layout are in `Q8_ISA_CIRCUIT_MANIFEST.json`.

## Canary budget and limitations

- 13 validation examples × 3 bases = 39 circuits; 128 shots/circuit = **4,992 shots**.
- Cost, QPU duration, available quota and account resource units are unknown; no values are invented.
- The stored MPS comparison uses the same validation examples and 128-shot features. The canary measures feature transfer only; accuracy on 13 examples is not a statistical validation.

## Authorization gate

**No Sampler was initialized and no job was submitted.** This report is the pre-submission review gate. Do not call `SamplerV2.run()` until the user explicitly authorizes the campaign after reviewing backend/calibration, layout, compiled circuits, budget, hashes and risks.
"""
    (OUTPUT_DIR / "Q8_PHYSICAL_CANARY_PREFLIGHT.md").write_text(
        report, encoding="utf-8"
    )
    (OUTPUT_DIR / "Q8_PHYSICAL_CANARY_RESULTS.md").write_text(
        "# Q8 physical canary — awaiting authorization\n\n"
        "The 39 ISA circuits are prepared and locally validated, but no QPU job has been submitted. "
        "No physical counts, Job IDs, QPU-vs-MPS errors, correlations, or measurement-distribution fidelity values exist yet. "
        "The existing MPS expectations are in `Q8_QPU_VS_MPS_FEATURES.csv`; hardware fields remain blank. "
        "This is a feature-transfer canary, not a classification-validation result. "
        "Do not interpret the 13-example subset as a statistically reliable accuracy estimate.\n",
        encoding="utf-8",
    )
    print(f"Canary circuits prepared under {OUTPUT_DIR}")
    print(f"Backend operational: {current_snapshot['backend']['operational']}")
    print(f"Initial layout: {selected_layout}")
    print(f"Circuits: {len(compiled_entries)}; shots: {len(compiled_entries) * SHOTS}")
    print("Sampler initialized: no; jobs submitted: no")
    return OUTPUT_DIR


if __name__ == "__main__":
    prepare_canary()
