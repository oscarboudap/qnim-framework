"""Offline audit of a completed Q8 canary; never contacts IBM Runtime."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Operator

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "results" / "hardware_research" / "qnim_v2_real_qpu"
CANARY_DIR = BASE_DIR / "q8_first_physical_canary"
EXECUTION_ROOT = CANARY_DIR / "execution"
POSTMORTEM_ROOT = CANARY_DIR / "postmortems"
MODEL_DIR = BASE_DIR / "q8_first_hardware"
RECOVERY_DIR = BASE_DIR / "q8_readout_recovery_v1"
JOB_ID = "dc4q82lhdvas73bq5m20"
MODEL_ID = "QNIM_Q8_HW_V1_TRAINED_THETA_NEW_READOUT"
BACKEND = "ibm_marrakesh"
INSTANCE = "open-instance"
LAYOUT = [97, 107, 108, 109, 118, 129, 128, 127]
BASES = ("Z", "X", "Y")
N_CLASSES = 13
N_PUBS = 39
SHOTS = 128
FEATURES_PER_BASE = 15
Z_95 = 1.96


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


def _verify_file_sha256(path: Path, expected: str, artifact: str) -> str:
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(f"{artifact} SHA-256 mismatch")
    return actual


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_json_new(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _write_csv_new(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _locate_execution() -> Path:
    matches = []
    for candidate in EXECUTION_ROOT.iterdir():
        metadata_path = candidate / "Q8_EXECUTION_METADATA.json"
        if metadata_path.is_file():
            metadata = _read_json(metadata_path)
            if metadata.get("job_id") == JOB_ID:
                matches.append(candidate)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one local execution for {JOB_ID}, found {len(matches)}"
        )
    return matches[0]


def _expectation(
    counts: dict[str, int], logical_qubits: list[int], shots: int
) -> float:
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots <= 0:
        raise ValueError("Shots must be a positive integer")
    if not logical_qubits:
        raise ValueError("At least one logical qubit is required")
    if any(
        isinstance(qubit, bool)
        or not isinstance(qubit, (int, np.integer))
        or qubit < 0
        or qubit >= 8
        for qubit in logical_qubits
    ):
        raise ValueError("Logical qubit indices must be integers in [0, 7]")
    if len(set(logical_qubits)) != len(logical_qubits):
        raise ValueError("Logical qubit indices must be unique")
    if not counts:
        raise ValueError("Counts distribution must not be empty")
    validated_counts = {}
    for bitstring, count in counts.items():
        if not isinstance(bitstring, str):
            raise ValueError(f"Invalid count key: {bitstring!r}")
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise ValueError(f"Count must be an integer: {count!r}")
        if count <= 0:
            raise ValueError(f"Count must be positive: {count!r}")
        bits = bitstring.replace(" ", "")
        if len(bits) != 8 or set(bits) - {"0", "1"}:
            raise ValueError(f"Invalid eight-bit count key: {bitstring!r}")
        validated_counts[bits] = validated_counts.get(bits, 0) + int(count)
    if sum(validated_counts.values()) != shots:
        raise ValueError("Counts do not sum to the requested shots")
    total = 0
    for bits, count in validated_counts.items():
        parity = sum(int(bits[-1 - qubit]) for qubit in logical_qubits)
        total += (-1 if parity % 2 else 1) * count
    return total / shots


def _standard_error(expectation: float, shots: int) -> float:
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots <= 0:
        raise ValueError("Shots must be a positive integer")
    if not math.isfinite(expectation) or expectation < -1.0 or expectation > 1.0:
        raise ValueError("Expectation must be finite and in [-1, 1]")
    return math.sqrt((1.0 - expectation * expectation) / shots)


def _validate_mps_sampling_provenance(
    feature_manifest: dict[str, Any],
) -> dict[str, Any]:
    extraction = feature_manifest.get("quantum_feature_extraction", {})
    validation_seed = extraction.get("validation_seed_shared_by_theta_variants")
    if (
        extraction.get("backend") != "Qiskit Aer matrix_product_state"
        or extraction.get("simulator_only") is not True
        or extraction.get("shots_per_circuit") != SHOTS
        or isinstance(validation_seed, bool)
        or not isinstance(validation_seed, int)
        or validation_seed < 0
    ):
        raise ValueError("MPS feature archive lacks verified 128-shot sampling provenance")
    return {
        "backend": extraction["backend"],
        "shots_per_circuit": SHOTS,
        "validation_seed": validation_seed,
        "estimator": (
            "Empirical Pauli-parity means decoded from Aer get_counts output; "
            "not exact statevector expectations"
        ),
        "finite_shot_sampling": True,
        "standard_error_applicable": True,
    }


def _expected_observables(basis: str) -> set[str]:
    return {
        *[f"{basis}_q{qubit}" for qubit in range(8)],
        *[
            f"{basis}{basis}_q{qubit}_q{qubit + 1}"
            for qubit in range(7)
        ],
    }


def _validate_pub_feature_vectors(
    entries: list[dict[str, Any]], vectors: list[dict[str, Any]]
) -> None:
    expected: dict[tuple[str, str], str] = {}
    circuit_ids = set()
    for entry in entries:
        circuit_id = entry["circuit_id"]
        key = (entry["sample_id"], entry["basis"])
        if circuit_id in circuit_ids or key in expected or entry["basis"] not in BASES:
            raise ValueError("PUB manifest contains duplicate or invalid sample/basis entries")
        circuit_ids.add(circuit_id)
        expected[key] = circuit_id
    if len(entries) != N_PUBS:
        raise ValueError(f"Expected {N_PUBS} PUBs, got {len(entries)}")

    metadata_fields = {
        "sample_id",
        "class_id",
        "validation_row_index",
        "basis",
        "qpy_sha256",
        "shots",
    }
    vector_by_key = {}
    for vector in vectors:
        key = (vector["sample_id"], vector["basis"])
        if key in vector_by_key:
            raise ValueError(f"Duplicate feature vector for {key}")
        vector_by_key[key] = vector
    if set(vector_by_key) != set(expected):
        raise ValueError("Feature vectors contain missing or unexpected PUBs")

    for key, vector in vector_by_key.items():
        feature_names = set(vector) - metadata_fields
        if feature_names != _expected_observables(key[1]) or len(feature_names) != FEATURES_PER_BASE:
            raise ValueError(f"PUB {expected[key]} does not have exactly 15 expected features")


def _validate_measurement_map(
    actual_map: list[dict[str, int]], expected_map: list[dict[str, int]]
) -> None:
    if actual_map != expected_map or len(actual_map) != 8:
        raise ValueError("QPY measurement wiring does not preserve logical q[i] -> classical c[i]")


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _verify_source_hashes(
    execution_dir: Path,
    metadata: dict[str, Any],
    preflight: dict[str, Any],
    isa: dict[str, Any],
    budget: dict[str, Any],
    stored_calibration: dict[str, Any],
    current_calibration: dict[str, Any],
    readout_manifest: dict[str, Any],
    feature_manifest: dict[str, Any],
    source_manifest: dict[str, Any],
) -> dict[str, Any]:
    expected_hashes = metadata["artifact_hashes"]
    sources = {
        "budget_sha256": CANARY_DIR / "Q8_PHYSICAL_CANARY_BUDGET.json",
        "isa_manifest_sha256": CANARY_DIR / "Q8_ISA_CIRCUIT_MANIFEST.json",
        "stored_calibration_sha256": CANARY_DIR / "Q8_MARRAKESH_CALIBRATION.json",
        "source_model_manifest_sha256": MODEL_DIR / "Q8_MODEL_MANIFEST.json",
        "source_model_state_sha256": MODEL_DIR / source_manifest["model_state_file"],
        "readout_manifest_sha256": RECOVERY_DIR / "Q8_READOUT_MANIFEST.json",
        "readout_archive_sha256": RECOVERY_DIR / readout_manifest["readout_states"]["file"],
        "feature_manifest_sha256": RECOVERY_DIR / "Q8_FEATURE_MANIFEST.json",
        "feature_archive_sha256": RECOVERY_DIR / feature_manifest["feature_archive"]["file"],
    }
    if set(sources) != set(expected_hashes):
        raise ValueError("Execution metadata does not enumerate every frozen source artifact")
    actual_hashes = {
        name: _verify_file_sha256(path, expected_hashes[name], name)
        for name, path in sources.items()
    }
    current_path = execution_dir / "Q8_MARRAKESH_CALIBRATION_CURRENT.json"
    current_snapshot_hash = _sha256_file(current_path)
    if current_snapshot_hash != metadata["current_calibration_snapshot_sha256"]:
        raise ValueError("Current calibration snapshot hash mismatch")
    if preflight["current_calibration_snapshot_sha256"] != current_snapshot_hash:
        raise ValueError("Preflight and execution metadata reference different current snapshots")
    if preflight["artifact_hashes"] != expected_hashes:
        raise ValueError("Preflight artifact hashes differ from execution metadata")
    if budget["model_hashes"]["source_model_state_sha256"] != actual_hashes[
        "source_model_state_sha256"
    ]:
        raise ValueError("Budget/source model state hashes disagree")
    if isa["model_components"]["frozen_model_state_sha256"] != actual_hashes[
        "source_model_state_sha256"
    ]:
        raise ValueError("ISA manifest/source model state hashes disagree")
    if stored_calibration["captured_at_utc"] != budget[
        "calibration_snapshot_captured_at_utc"
    ]:
        raise ValueError("Stored calibration timestamp differs from the budget")
    if current_calibration["backend"]["name"] != BACKEND:
        raise ValueError("Current calibration snapshot names a different backend")

    state_path = sources["source_model_state_sha256"]
    with np.load(state_path, allow_pickle=False) as state:
        for name, expected in source_manifest["component_sha256"].items():
            if _array_sha256(state[name]) != expected:
                raise ValueError(f"Frozen model array hash mismatch: {name}")
        trained_theta = state["theta"].copy()
    theta_hash = source_manifest["component_sha256"]["theta"]
    if theta_hash != readout_manifest["theta_variants"]["trained"]["theta_sha256"]:
        raise ValueError("Recovered readout does not reference the frozen trained theta")
    if theta_hash != budget["model_hashes"]["theta_trained_array_sha256"]:
        raise ValueError("Trained theta hash differs from the canary budget")
    if readout_manifest["frozen_source_model_state_sha256"] != actual_hashes[
        "source_model_state_sha256"
    ]:
        raise ValueError("Readout manifest does not reference the frozen model state")
    if feature_manifest["frozen_model_state_sha256"] != actual_hashes[
        "source_model_state_sha256"
    ]:
        raise ValueError("Feature manifest does not reference the frozen model state")
    mps_sampling = _validate_mps_sampling_provenance(feature_manifest)
    readout_path = sources["readout_archive_sha256"]
    with np.load(readout_path, allow_pickle=False) as readout:
        for name, expected in budget["model_hashes"][
            "readout_trained_arrays_sha256"
        ].items():
            if _array_sha256(readout[name]) != expected:
                raise ValueError(f"Readout array hash mismatch: {name}")
    expected_components = {
        "frozen_model_state_sha256": actual_hashes["source_model_state_sha256"],
        "trained_theta_sha256": theta_hash,
        "pca_mean_sha256": source_manifest["component_sha256"]["pca_mean"],
        "pca_components_sha256": source_manifest["component_sha256"][
            "pca_components"
        ],
        "scaler_mean_sha256": source_manifest["component_sha256"]["scaler_mean"],
        "scaler_scale_sha256": source_manifest["component_sha256"]["scaler_scale"],
        "new_readout_archive_sha256": actual_hashes["readout_archive_sha256"],
        "feature_archive_sha256": actual_hashes["feature_archive_sha256"],
    }
    if isa["model_components"] != expected_components:
        raise ValueError("ISA model component hashes differ from frozen source artifacts")
    model_hashes = budget["model_hashes"]
    budget_component_hashes = {
        "frozen_model_state_sha256": model_hashes["source_model_state_sha256"],
        "trained_theta_sha256": model_hashes["theta_trained_array_sha256"],
        "pca_mean_sha256": model_hashes["pca_mean_array_sha256"],
        "pca_components_sha256": model_hashes["pca_components_array_sha256"],
        "scaler_mean_sha256": model_hashes["scaler_mean_array_sha256"],
        "scaler_scale_sha256": model_hashes["scaler_scale_array_sha256"],
        "new_readout_archive_sha256": model_hashes["readout_archive_sha256"],
        "feature_archive_sha256": model_hashes["feature_archive_sha256"],
    }
    if budget_component_hashes != expected_components:
        raise ValueError("Budget component hashes differ from frozen source artifacts")
    if (
        source_manifest.get("dataset", {}).get("test_accessed") is not False
        or readout_manifest.get("test_accessed") is not False
        or feature_manifest.get("test_accessed") is not False
        or metadata.get("test_accessed") is not False
    ):
        raise ValueError("A source manifest does not certify TEST exclusion")

    return {
        "hashes_verified": actual_hashes,
        "current_calibration_snapshot_sha256": current_snapshot_hash,
        "mps_sampling": mps_sampling,
        "test_accessed": False,
        "trained_theta": trained_theta,
    }


def _load_and_verify_feature_archive(
    feature_manifest: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    feature_path = RECOVERY_DIR / feature_manifest["feature_archive"]["file"]
    with np.load(feature_path, allow_pickle=False) as archive:
        if any("test" in key.casefold() for key in archive.files):
            raise ValueError("Feature archive contains an unexpected TEST array")
        for name, expected in feature_manifest["feature_archive"][
            "array_sha256"
        ].items():
            if _array_sha256(archive[name]) != expected:
                raise ValueError(f"Feature array hash mismatch: {name}")
        values = archive["quantum_validation_trained_theta"].copy()
        angles = archive["X_validation_angles"].copy()
    if values.shape != (650, 45):
        raise ValueError(f"Unexpected MPS validation feature shape: {values.shape}")
    if angles.shape != (650, 8):
        raise ValueError(f"Unexpected validation angle shape: {angles.shape}")
    return values, angles


def _bound_logical_circuit(
    angles: np.ndarray, theta: np.ndarray, basis: str, circuit_id: str
) -> QuantumCircuit:
    inputs = ParameterVector("x", 8)
    weights = ParameterVector("theta", 48)
    circuit = QuantumCircuit(8)
    index = 0
    for _ in range(3):
        for qubit in range(8):
            circuit.ry(inputs[qubit], qubit)
            circuit.rz(inputs[qubit], qubit)
        for qubit in range(8):
            circuit.ry(weights[index], qubit)
            circuit.rz(weights[index + 1], qubit)
            index += 2
        for start in (0, 1):
            for left in range(start, 7, 2):
                circuit.cx(left, left + 1)
    if basis == "X":
        for qubit in range(8):
            circuit.h(qubit)
    elif basis == "Y":
        for qubit in range(8):
            circuit.sdg(qubit)
            circuit.h(qubit)
    bindings = {
        parameter: float(value) for parameter, value in zip(inputs, angles)
    }
    bindings.update(
        {parameter: float(value) for parameter, value in zip(weights, theta)}
    )
    bound = circuit.assign_parameters(bindings, inplace=False)
    bound.measure_all()
    bound.name = circuit_id
    if bound.num_parameters:
        raise ValueError(f"Reconstructed circuit has free parameters: {circuit_id}")
    return bound


def _logicalize_qpy(circuit: QuantumCircuit) -> QuantumCircuit:
    physical_to_logical = {
        physical: logical for logical, physical in enumerate(LAYOUT)
    }
    logical = QuantumCircuit(8, 8)
    logical.global_phase = circuit.global_phase
    for item in circuit.data:
        if item.operation.name == "barrier":
            continue
        logical_qubits = []
        for qubit in item.qubits:
            physical = circuit.find_bit(qubit).index
            if physical not in physical_to_logical:
                raise ValueError(f"QPY circuit uses unselected physical qubit {physical}")
            logical_qubits.append(logical.qubits[physical_to_logical[physical]])
        classical_bits = [
            logical.clbits[circuit.find_bit(bit).index] for bit in item.clbits
        ]
        logical.append(item.operation, logical_qubits, classical_bits)
    return logical


def _audit_pub_data(
    execution_dir: Path,
    isa: dict[str, Any],
    budget: dict[str, Any],
    mps_features: np.ndarray,
    validation_angles: np.ndarray,
    trained_theta: np.ndarray,
    original_rows: list[dict[str, str]],
    ledger: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    entries = isa["transpilation"]["compiled_circuits"]
    if len(entries) != N_PUBS:
        raise ValueError(f"Manifest has {len(entries)} PUBs, expected 39")
    expected_samples = {
        f"val_c{int(item['class_id']):02d}_row{int(item['validation_row_index']):03d}":
        (int(item["class_id"]), int(item["validation_row_index"]))
        for item in budget["selected_validation_rows"]
    }
    if len(expected_samples) != N_CLASSES:
        raise ValueError("Budget does not list exactly 13 distinct examples")

    raw_dir = execution_dir / "QPU_RAW_COUNTS"
    raw_files = sorted(raw_dir.glob("*.json"))
    expected_ids = {entry["circuit_id"] for entry in entries}
    if len(raw_files) != N_PUBS or {path.stem for path in raw_files} != expected_ids:
        raise ValueError("Raw-count files are missing, duplicated, or unexpected")

    intent_events = [event for event in ledger if event.get("event") == "SUBMISSION_INTENT"]
    accepted_events = [event for event in ledger if event.get("event") == "JOB_ACCEPTED"]
    persisted_events = [event for event in ledger if event.get("event") == "RESULTS_PERSISTED"]
    if (
        len(intent_events) != 1
        or len(accepted_events) != 1
        or len(persisted_events) != 1
        or accepted_events[0].get("job_id") != JOB_ID
        or persisted_events[0].get("job_id") != JOB_ID
    ):
        raise ValueError("Ledger does not show exactly one accepted and persisted job")
    if any(event.get("event") in {"SUBMISSION_UNKNOWN", "RESULT_PROCESSING_FAILED"} for event in ledger):
        raise ValueError("Ledger contains an ambiguous or failed result event")
    qpy_hashes_in_ledger = intent_events[0].get("qpy_sha256", [])
    if len(qpy_hashes_in_ledger) != N_PUBS:
        raise ValueError("Submission intent does not record 39 QPY hashes")

    original_by_key = {
        (row["sample_id"], row["basis"], row["observable"]): row
        for row in original_rows
    }
    if len(original_by_key) != len(original_rows) or len(original_rows) != N_PUBS * FEATURES_PER_BASE:
        raise ValueError("Original QPU/MPS CSV has duplicate or missing observable rows")
    feature_rows: list[dict[str, Any]] = []
    vectors: list[dict[str, Any]] = []
    distribution_by_id: dict[str, Any] = {}
    seen_pub_ids = set()
    basis_hist = Counter()
    class_hist = Counter()
    equivalence_checks = 0

    for index, entry in enumerate(entries):
        circuit_id = entry["circuit_id"]
        if circuit_id in seen_pub_ids:
            raise ValueError(f"Duplicate PUB in ISA manifest: {circuit_id}")
        seen_pub_ids.add(circuit_id)
        sample_id = entry["sample_id"]
        if sample_id not in expected_samples:
            raise ValueError(f"PUB references an unselected validation example: {sample_id}")
        class_id, validation_index = expected_samples[sample_id]
        if (
            int(entry["class_id"]) != class_id
            or int(entry["validation_row_index"]) != validation_index
            or circuit_id != f"{sample_id}_{entry['basis']}"
        ):
            raise ValueError(f"PUB metadata does not match the selected validation row: {circuit_id}")
        basis = entry["basis"]
        basis_hist[basis] += 1
        class_hist[class_id] += 1

        qpy_path = CANARY_DIR / "compiled_circuits" / entry["qpy_file"]
        qpy_hash = _verify_file_sha256(
            qpy_path, entry["qpy_sha256"], f"QPY {circuit_id}"
        )
        if qpy_hash != qpy_hashes_in_ledger[index]:
            raise ValueError(f"QPY hash mismatch for {circuit_id}")
        with qpy_path.open("rb") as stream:
            circuit = qpy.load(stream)[0]
        if circuit.num_parameters or circuit.metadata.get("basis") != basis:
            raise ValueError(f"QPY parameter/basis metadata mismatch for {circuit_id}")
        if circuit.layout.final_index_layout(filter_ancillas=True) != LAYOUT:
            raise ValueError(f"QPY final layout mismatch for {circuit_id}")
        expected_measurement_map = [
            {
                "logical_qubit": logical,
                "physical_qubit": LAYOUT[logical],
                "classical_bit": logical,
            }
            for logical in range(8)
        ]
        if entry["measurement_map"] != expected_measurement_map:
            raise ValueError(f"Manifest measurement map mismatch for {circuit_id}")
        actual_map = []
        for item in circuit.data:
            if item.operation.name != "measure":
                continue
            physical = circuit.find_bit(item.qubits[0]).index
            classical = circuit.find_bit(item.clbits[0]).index
            logical = LAYOUT.index(physical)
            actual_map.append(
                {
                    "logical_qubit": logical,
                    "physical_qubit": physical,
                    "classical_bit": classical,
                }
            )
        actual_map.sort(key=lambda item: item["logical_qubit"])
        try:
            _validate_measurement_map(actual_map, expected_measurement_map)
        except ValueError as error:
            raise ValueError(f"QPY measurement wiring mismatch for {circuit_id}") from error
        logicalized = _logicalize_qpy(circuit)
        expected_logical = _bound_logical_circuit(
            validation_angles[validation_index],
            trained_theta,
            basis,
            circuit_id,
        )
        actual_unitary = logicalized.remove_final_measurements(inplace=False)
        expected_unitary = expected_logical.remove_final_measurements(inplace=False)
        if not Operator(actual_unitary).equiv(Operator(expected_unitary)):
            raise ValueError(f"QPY unitary differs from the frozen logical circuit: {circuit_id}")
        equivalence_checks += 1

        raw_path = raw_dir / f"{circuit_id}.json"
        raw_record = _read_json(raw_path)
        if (
            raw_record.get("circuit_id") != circuit_id
            or raw_record.get("sample_id") != sample_id
            or raw_record.get("basis") != basis
            or int(raw_record.get("class_id", -1)) != class_id
            or int(raw_record.get("shots_requested", -1)) != SHOTS
            or int(raw_record.get("shots_observed", -1)) != SHOTS
            or raw_record.get("qpy_sha256") != qpy_hash
        ):
            raise ValueError(f"Raw-count metadata mismatch for {circuit_id}")
        counts = {str(key): int(value) for key, value in raw_record["counts"].items()}
        if not counts or any(value <= 0 for value in counts.values()):
            raise ValueError(f"Empty or invalid count distribution for {circuit_id}")
        if any(len(key.replace(" ", "")) != 8 for key in counts):
            raise ValueError(f"Count key width is not 8 for {circuit_id}")
        if sum(counts.values()) != SHOTS:
            raise ValueError(f"Count distribution does not sum to 128 for {circuit_id}")
        entropy = -sum(
            (value / SHOTS) * math.log2(value / SHOTS) for value in counts.values()
        )
        distribution_by_id[circuit_id] = {
            "unique_bitstrings": len(counts),
            "max_bitstring_probability": max(counts.values()) / SHOTS,
            "shannon_entropy_bits": entropy,
        }

        vector = {
            "sample_id": sample_id,
            "class_id": class_id,
            "validation_row_index": validation_index,
            "basis": basis,
            "qpy_sha256": qpy_hash,
            "shots": SHOTS,
        }
        for feature_index, original in enumerate(
            row for row in original_rows
            if row["sample_id"] == sample_id and row["basis"] == basis
        ):
            logical_qubits = [
                int(value.strip().removeprefix("q"))
                for value in original["logical_qubits"].split(",")
            ]
            expected_qubits = (
                [feature_index]
                if feature_index < 8
                else [feature_index - 8, feature_index - 7]
            )
            if logical_qubits != expected_qubits:
                raise ValueError(
                    f"Feature order/logical qubits mismatch for {circuit_id}, "
                    f"observable {original['observable']}"
                )
            prefix = basis if len(logical_qubits) == 1 else basis * 2
            expected_name = prefix + "_" + "_".join(
                f"q{qubit}" for qubit in logical_qubits
            )
            if original["observable"] != expected_name:
                raise ValueError(f"Observable label mismatch: {original['observable']}")
            qpu_value = _expectation(counts, logical_qubits, SHOTS)
            mps_value = float(original["mps_expectation_128_shot"])
            mps_index = BASES.index(basis) * FEATURES_PER_BASE + feature_index
            archived_mps_value = float(mps_features[validation_index, mps_index])
            if not math.isclose(mps_value, archived_mps_value, abs_tol=1e-12):
                raise ValueError(
                    f"MPS CSV differs from exact feature archive for {sample_id}/{basis}"
                )
            if not math.isclose(
                float(original["qpu_expectation"]), qpu_value, abs_tol=1e-12
            ):
                raise ValueError(
                    f"Stored QPU feature differs from independent count decode for {circuit_id}"
                )
            qpu_se = _standard_error(qpu_value, SHOTS)
            mps_se = _standard_error(mps_value, SHOTS)
            difference = qpu_value - mps_value
            difference_se = math.sqrt(qpu_se * qpu_se + mps_se * mps_se)
            relative = (
                abs(difference) / abs(mps_value)
                if abs(mps_value) > 1e-12
                else None
            )
            z_score = difference / difference_se if difference_se > 0 else None
            within_95 = (
                abs(difference) <= Z_95 * difference_se
                if difference_se > 0
                else difference == 0
            )
            derived = dict(original)
            derived.update(
                {
                    "qpu_standard_error": qpu_se,
                    "qpu_ci95_low": max(-1.0, qpu_value - Z_95 * qpu_se),
                    "qpu_ci95_high": min(1.0, qpu_value + Z_95 * qpu_se),
                    "mps_standard_error": mps_se,
                    "difference_standard_error_independent_shots": difference_se,
                    "difference_ci95_low": difference - Z_95 * difference_se,
                    "difference_ci95_high": difference + Z_95 * difference_se,
                    "absolute_relative_difference": relative,
                    "difference_z_score_approx": z_score,
                    "within_combined_normal_95_interval": within_95,
                }
            )
            feature_rows.append(derived)
            vector[original["observable"]] = qpu_value
        if len(vector) != 6 + FEATURES_PER_BASE:
            raise ValueError(f"Incomplete 15-feature vector for {circuit_id}")
        vectors.append(vector)

    _validate_pub_feature_vectors(entries, vectors)
    if len(seen_pub_ids) != N_PUBS or basis_hist != Counter({"Z": 13, "X": 13, "Y": 13}):
        raise ValueError(f"Expected 13 PUBs per basis, got {dict(basis_hist)}")
    if class_hist != Counter({class_id: 3 for class_id in range(N_CLASSES)}):
        raise ValueError("Every class must have exactly one example in each basis")
    if len(feature_rows) != 585 or len(vectors) != 39:
        raise ValueError("Reconstructed feature result count is not 585/39")

    diagnostics = {
        "pub_count": len(seen_pub_ids),
        "logical_isa_equivalence_checks": equivalence_checks,
        "basis_counts": dict(basis_hist),
        "class_pub_counts": {str(key): value for key, value in sorted(class_hist.items())},
        "observed_shots_total": len(raw_files) * SHOTS,
        "raw_distribution_summary": {
            "unique_bitstrings_min": min(x["unique_bitstrings"] for x in distribution_by_id.values()),
            "unique_bitstrings_median": float(np.median([
                x["unique_bitstrings"] for x in distribution_by_id.values()
            ])),
            "unique_bitstrings_max": max(x["unique_bitstrings"] for x in distribution_by_id.values()),
            "max_occupied_state_probability_max": max(
                x["max_bitstring_probability"] for x in distribution_by_id.values()
            ),
            "shannon_entropy_bits_min": min(
                x["shannon_entropy_bits"] for x in distribution_by_id.values()
            ),
            "shannon_entropy_bits_max": max(
                x["shannon_entropy_bits"] for x in distribution_by_id.values()
            ),
        },
        "per_pub_distributions": distribution_by_id,
    }
    return feature_rows, vectors, diagnostics


def _summarize_features(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_basis: dict[str, Any] = {}
    feature_tables: dict[str, list[dict[str, Any]]] = {}
    all_qpu = np.asarray([float(row["qpu_expectation"]) for row in rows])
    all_mps = np.asarray([float(row["mps_expectation_128_shot"]) for row in rows])
    for basis in BASES:
        selected = [row for row in rows if row["basis"] == basis]
        qpu = np.asarray([float(row["qpu_expectation"]) for row in selected])
        mps = np.asarray([float(row["mps_expectation_128_shot"]) for row in selected])
        diffs = qpu - mps
        rmse = float(np.sqrt(np.mean(diffs * diffs)))
        z_scores = [
            abs(float(row["difference_z_score_approx"]))
            for row in selected
            if row["difference_z_score_approx"] is not None
        ]
        within_95 = sum(
            bool(row["within_combined_normal_95_interval"]) for row in selected
        )
        by_basis[basis] = {
            "observable_count": len(selected),
            "qpu_mean": float(np.mean(qpu)),
            "qpu_standard_deviation_across_observables": float(np.std(qpu, ddof=1)),
            "qpu_min": float(np.min(qpu)),
            "qpu_max": float(np.max(qpu)),
            "mps_mean": float(np.mean(mps)),
            "mae": float(np.mean(np.abs(diffs))),
            "rmse": rmse,
            "mean_signed_difference_qpu_minus_mps": float(np.mean(diffs)),
            "pearson_correlation_across_observables": _pearson(qpu, mps),
            "within_combined_approx_95_percent_interval": within_95,
            "outside_combined_approx_95_percent_interval": len(selected) - within_95,
            "max_absolute_approx_difference_z_score": max(z_scores) if z_scores else None,
            "relative_difference_undefined_due_to_zero_mps": sum(
                abs(float(row["mps_expectation_128_shot"])) <= 1e-12
                for row in selected
            ),
        }
        feature_table = []
        for feature_name in dict.fromkeys(
            row["observable"] for row in selected
        ):
            feature_rows = [row for row in selected if row["observable"] == feature_name]
            p_values = np.asarray(
                [float(row["qpu_expectation"]) for row in feature_rows]
            )
            m_values = np.asarray(
                [float(row["mps_expectation_128_shot"]) for row in feature_rows]
            )
            relative_values = [
                float(row["absolute_relative_difference"])
                for row in feature_rows
                if row["absolute_relative_difference"] is not None
            ]
            feature_table.append(
                {
                    "observable": feature_name,
                    "kind": feature_rows[0]["observable_type"],
                    "qpu_mean_over_examples": float(np.mean(p_values)),
                    "mps_mean_over_examples": float(np.mean(m_values)),
                    "mean_absolute_difference": float(np.mean(np.abs(p_values - m_values))),
                    "rmse_over_examples": float(np.sqrt(np.mean((p_values - m_values) ** 2))),
                    "mean_absolute_relative_difference": (
                        float(np.mean(relative_values)) if relative_values else None
                    ),
                    "relative_difference_defined_examples": len(relative_values),
                    "relative_difference_undefined_examples": len(feature_rows)
                    - len(relative_values),
                }
            )
        feature_tables[basis] = feature_table

    overall_diff = all_qpu - all_mps
    return {
        "interpretation": (
            "Descriptive feature-transfer comparison only. Thirteen selected "
            "examples do not support classification-performance or generalization claims."
        ),
        "total_observable_count": len(rows),
        "shots_per_qpu_pub": SHOTS,
        "mps_shots_per_circuit": SHOTS,
        "overall": {
            "mae": float(np.mean(np.abs(overall_diff))),
            "rmse": float(np.sqrt(np.mean(overall_diff * overall_diff))),
            "mean_signed_difference_qpu_minus_mps": float(np.mean(overall_diff)),
            "pearson_correlation_across_585_observables": _pearson(all_qpu, all_mps),
            "relative_difference_undefined_due_to_zero_mps": sum(
                abs(float(row["mps_expectation_128_shot"])) <= 1e-12
                for row in rows
            ),
        },
        "by_basis": by_basis,
        "per_feature_by_basis": feature_tables,
        "largest_absolute_differences": {
            basis: [
                {
                    "sample_id": row["sample_id"],
                    "class_id": int(row["class_id"]),
                    "observable": row["observable"],
                    "qpu": float(row["qpu_expectation"]),
                    "mps": float(row["mps_expectation_128_shot"]),
                    "difference": float(row["qpu_minus_mps"]),
                    "absolute_difference": float(row["absolute_error"]),
                    "approx_difference_z_score": row["difference_z_score_approx"],
                }
                for row in sorted(
                    (item for item in rows if item["basis"] == basis),
                    key=lambda item: float(item["absolute_error"]),
                    reverse=True,
                )[:5]
            ]
            for basis in BASES
        },
    }


def _markdown_report(
    execution_dir: Path,
    output_dir: Path,
    metadata: dict[str, Any],
    authorization: dict[str, Any],
    preflight: dict[str, Any],
    audit: dict[str, Any],
    summary: dict[str, Any],
    inventory: list[dict[str, Any]],
) -> str:
    basis_table = [
        "| Base | Observable n | QPU mean | QPU SD | MAE | RMSE | Bias QPU−MPS | Pearson | Outside approx. 95% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for basis in BASES:
        item = summary["by_basis"][basis]
        pearson = "n/a" if item["pearson_correlation_across_observables"] is None else f"{item['pearson_correlation_across_observables']:.4f}"
        basis_table.append(
            f"| {basis} | {item['observable_count']} | {item['qpu_mean']:.4f} | "
            f"{item['qpu_standard_deviation_across_observables']:.4f} | "
            f"{item['mae']:.4f} | {item['rmse']:.4f} | "
            f"{item['mean_signed_difference_qpu_minus_mps']:.4f} | {pearson} | "
            f"{item['outside_combined_approx_95_percent_interval']} |"
        )

    feature_lines = [
        "| Base | Feature | Kind | Mean QPU | Mean Aer/MPS | MAE | RMSE | Mean rel. abs. diff. | n válido |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for basis in BASES:
        for item in summary["per_feature_by_basis"][basis]:
            relative = (
                "n/a"
                if item["mean_absolute_relative_difference"] is None
                else f"{100 * item['mean_absolute_relative_difference']:.1f}%"
            )
            feature_lines.append(
                f"| {basis} | {item['observable']} | {item['kind']} | "
                f"{item['qpu_mean_over_examples']:.4f} | "
                f"{item['mps_mean_over_examples']:.4f} | "
                f"{item['mean_absolute_difference']:.4f} | "
                f"{item['rmse_over_examples']:.4f} | {relative} | "
                f"{item['relative_difference_defined_examples']}/13 |"
            )

    file_lines = [
        "| Archivo local de ejecución | Contenido |",
        "|---|---|",
        "| `Q8_EXECUTION_METADATA.json` | Job ID, estado, backend/instancia, timestamps, campañas y hashes fuente. |",
        "| `Q8_EXECUTION_PREFLIGHT.json` | Gates previos, límites solicitados y estado de preflight; no es el resultado final del job. |",
        "| `Q8_AUTHORIZATION.json` | Autorizador y alcance registrado. |",
        "| `submission_ledger.jsonl` | Intención, job aceptado y persistencia de resultados; append-only. |",
        "| `execution_events.jsonl` | Eventos de ejecución equivalentes al ledger. |",
        "| `Q8_MARRAKESH_CALIBRATION_CURRENT.json` | Target, coupling, propiedades y calibraciones capturados antes del envío. |",
        "| `Q8_PHYSICAL_CANARY_RESULTS.md` | Resumen operativo del job; no presenta accuracy. |",
        "| `Q8_QPU_VS_MPS_FEATURES.csv` | 585 filas con features QPU, MPS y diferencias. |",
        "| `Q8_FEATURE_TRANSFER_SUMMARY.json` | Resumen descriptivo QPU/MPS creado tras la ejecución. |",
        "| `QPU_RAW_COUNTS/` | 39 JSON originales, uno por PUB, con distribuciones y hashes QPY. |",
    ]
    checks = [
        f"- {name}: {'PASS' if passed else 'FAIL'} — {details}"
        for name, passed, details in audit["checks"]
    ]
    top_lines = []
    for basis in BASES:
        top_lines.append(f"\n### {basis}: mayores diferencias absolutas")
        top_lines.append("| Ejemplo | Observable | QPU | Aer/MPS | Δ |")
        top_lines.append("|---|---|---:|---:|---:|")
        for item in summary["largest_absolute_differences"][basis]:
            top_lines.append(
                f"| {item['sample_id']} | {item['observable']} | {item['qpu']:.4f} | "
                f"{item['mps']:.4f} | {item['difference']:.4f} |"
            )
    overall = summary["overall"]
    inventory_lines = [
        f"- `{item['path']}` — {item['size_bytes']} bytes; SHA-256 `{item['sha256']}`"
        for item in inventory
    ]
    return f"""# Q8 Physical Canary Postmortem

## Resumen ejecutivo

El registro local identifica el job `{metadata['job_id']}` como `{metadata['job_status']}`, en `{metadata['backend']}` / `{metadata['instance']}`. Se recibieron los 39 PUBs esperados, con 128 counts por PUB (4.992 shots observados). Los conteos crudos pasan la validación de integridad, el mapeo de medida QPY coincide con el manifiesto y la reconstrucción independiente reproduce las 585 expectativas QPU guardadas.

Comparación descriptiva con Aer/MPS: MAE global {overall['mae']:.5f}, RMSE {overall['rmse']:.5f}, sesgo medio QPU−MPS {overall['mean_signed_difference_qpu_minus_mps']:.5f}, correlación Pearson entre 585 observables {overall['pearson_correlation_across_585_observables']:.4f}. No es una evaluación de clasificación.

## Trazabilidad

- Job ID: `{metadata['job_id']}`; estado final registrado: `{metadata['job_status']}`.
- Backend/instancia: `{metadata['backend']}` / `{metadata['instance']}`.
- Modelo: `{metadata['model_id']}`.
- Envío UTC: `{metadata['submitted_at_utc']}`; colección final UTC: `{metadata['completed_at_utc']}`.
- Protocolo: {metadata['pub_count']} PUBs, {metadata['shots_per_pub']} shots/PUB, {metadata['total_shots']} shots.
- Ejemplos: 13, uno por clase; bases Z/X/Y, 13 PUBs por base.
- Layout físico: `{metadata['layout']}`.
- Autorizador guardado: `{authorization.get('authorized_by')}`. El manifiesto ISA original aún conserva `explicit_execution_authorization_received=false`; la autorización efectiva está registrada por separado en `Q8_AUTHORIZATION.json` y el ledger.
- Esta auditoría solo leyó archivos locales. No consultó IBM Runtime ni creó Sampler.

## Integridad y verificaciones

Carpeta original: `{execution_dir}`. Ningún archivo de esa carpeta fue modificado. Los artefactos derivados se guardan en `{output_dir}`.

{chr(10).join(checks)}

### Archivos de la ejecución original

{chr(10).join(file_lines)}

El inventario exhaustivo de cada archivo, incluidos los 39 JSON de conteos con tamaño y SHA-256, está en `Q8_POSTMORTEM_INTEGRITY.json`:

{chr(10).join(inventory_lines)}

Los hashes de los nueve artefactos fuente se cotejaron con los hashes congelados en los manifiestos/metadata; los 39 QPY se cotejaron con el manifiesto ISA y el ledger. Para los JSON crudos de conteos no se encontró un hash previo autenticado en metadata: sus SHA-256 de este inventario son fingerprints calculados durante el postmortem, no prueba criptográfica independiente de que los bytes no cambiaran antes de la auditoría. Su contenido sí pasó validación estructural y reconstrucción cruzada con el CSV persistido.

## Conteos, orden de bits y reconstrucción

- Cada conteo tiene una clave binaria de 8 bits; cada PUB suma exactamente 128 shots. No hay PUBs ausentes ni duplicados.
- QPY/manifest: para cada bit, `logical q[i] -> physical LAYOUT[i] -> classical c[i]`; el registro clásico QPY es `meas[0..7]`.
- En la representación de counts de Qiskit, la cadena se imprime como `c[7]...c[0]`; por tanto `c[0]` es el carácter de más a la derecha. La reconstrucción usa `bits[-1-i]`.
- Observable individual: `⟨P_i⟩ = Σ_s n_s (-1)^c_i / N`. Par adyacente: `⟨P_i P_(i+1)⟩ = Σ_s n_s (-1)^(c_i+c_(i+1)) / N`, donde P=Z, X o Y según la base medida.
- Cada valor reconstruido se contrastó con el CSV original; los 585 valores coinciden dentro de 1e-12. El orden vectorial por base es q0..q7 seguido de pares (q0,q1)..(q6,q7).
- Los vectores por ejemplo/base están en `Q8_FEATURE_VECTORS.csv`; la tabla larga y los intervalos están en `Q8_RECONSTRUCTED_FEATURES.csv`.

## Distribuciones y análisis por base

{chr(10).join(basis_table)}

Las estadísticas por feature promedian los 13 ejemplos; la tabla completa incluye los ocho observables individuales y los siete pares adyacentes para cada base. La diferencia relativa media se calcula solo cuando MPS no es cero; puede ser inestable si el denominador se aproxima a cero, por lo que MAE/RMSE son las métricas principales:

{chr(10).join(feature_lines)}

{chr(10).join(top_lines)}

## Aer/MPS frente al hardware

El MPS se comparó únicamente porque el feature archive congelado (`Q8_FEATURES.npz`) tiene el mismo hash registrado en los manifiestos de modelo, readout y ejecución. Para cada ejemplo y base, los 15 valores MPS del CSV coinciden con `quantum_validation_trained_theta[row, basis_offset:...]`; la theta entrenada coincide por SHA-256 con el modelo congelado. La preparación de QPU enlazó las mismas filas de validation y bases en los metadatos de los QPY. Por tanto, la comparación usa las mismas entradas y theta; los shots QPU y MPS se tratan como independientes bajo la hipótesis descrita a continuación.

`mps_expectation_128_shot` es la media empírica de paridades obtenida del `get_counts()` de Aer MPS, no una expectativa exacta de estado. El manifiesto de features registra backend `Qiskit Aer matrix_product_state`, 128 shots/circuito y semilla de validation `{audit['mps_sampling']['validation_seed']}`; el código de extracción ejecuta el backend con `shots` y convierte los counts a observables. Por tanto, el error estándar marginal de muestras ±1 es aplicable a esos valores archivados. La semilla fija permite repetir el muestreo bajo el mismo stack, pero no convierte el estimador de 128 shots en una expectativa exacta.

La independencia entre los shots QPU y MPS es una hipótesis explícita del cálculo de la diferencia, basada en que proceden de ejecuciones separadas. Los artefactos no permiten comprobar empíricamente la independencia ni estimar una covarianza entre ambos estimadores. Además, las ocho expectativas individuales y los siete pares adyacentes de un PUB se calculan sobre las mismas 128 cadenas de bits; las 15 características están correlacionadas entre sí. Los intervalos son marginales por característica y las comparaciones agregadas no modelan esa covarianza.

{chr(10).join(basis_table)}

Las diferencias relativas usan `|QPU−MPS|/|MPS|`; se dejan indefinidas cuando MPS=0. Errores estándar marginales se calcularon como `sqrt((1−mean²)/N)` para variables Pauli ±1 y N=128. El intervalo de la diferencia combina las varianzas marginales de QPU y MPS bajo la hipótesis de independencia entre adquisiciones. Es una aproximación normal descriptiva, sin corrección por 585 comparaciones ni por covarianza de características; no se interpreta como prueba confirmatoria. Las features con mayor MAE en la tabla son las discrepancias más grandes en esta muestra, pero 13 ejemplos no bastan para atribuirles sensibilidad causal específica al hardware.

## Calidad de medida y límites

- No se detectaron bitstrings inválidos, sumas de shots incorrectas, archivos duplicados/ausentes, mapeos lógicos-clásicos inconsistentes ni discrepancias entre conteos y features guardadas.
- Las diferencias QPU/MPS no aíslan ruido físico: incluyen shot noise en ambos sistemas, errores de calibración, deriva, posibles diferencias del stack y demás variabilidad. Los valores con mayor |Δ| son discrepancias observadas, no prueba causal de mayor sensibilidad al ruido.
- El snapshot local previo al envío registró calibración de Marrakesh y compatibilidad del Target; no se ha consultado una calibración posterior.
- Los límites máximos anunciados por backend para circuits/shots y la cuota IBM no estaban disponibles en el preflight local; el job completado confirma aceptación del payload solicitado, no la cuota restante.
- Los conteos se conservan; no se accedió a TEST, no se reentrenó el modelo y no se envió ningún job durante esta auditoría.

## Problemas o ambigüedades detectados

1. La autorización del job figura como `"researcher"` en `Q8_AUTHORIZATION.json` y el ledger, no como identidad personal verificable. El manifiesto ISA pre-envío mantiene su valor histórico `false`; no contradice el ledger, pero es una inconsistencia documental a aclarar en futuras campañas.
2. No hay consulta remota del estado IBM en esta auditoría por restricción expresa; `DONE` proviene de metadata/ledger locales y del resultado persistido.
3. Las calibraciones usadas fueron capturadas antes del envío; una actualización posterior no puede inferirse de los artefactos.

## Conclusiones científicas y próximos pasos

El canary demuestra que el circuito se ejecutó en el backend físico y que las 45 características por ejemplo se pudieron reconstruir y contrastar con Aer/MPS para 13 entradas. La correlación de observables es descriptiva; con 13 ejemplos no permite concluir rendimiento predictivo generalizable, exactitud robusta, superioridad clásica ni ventaja cuántica.

Como siguiente trabajo no físico: revisar las discrepancias por observable junto con calibraciones y el mapa de readout; después, diseñar una validación pre-registrada en más ejemplos de validation, con el modelo congelado y sin usar TEST hasta fijar el protocolo. Cualquier nuevo job requeriría una autorización y límite separados.
"""


def audit() -> Path:
    execution_dir = _locate_execution()
    metadata = _read_json(execution_dir / "Q8_EXECUTION_METADATA.json")
    preflight = _read_json(execution_dir / "Q8_EXECUTION_PREFLIGHT.json")
    authorization = _read_json(execution_dir / "Q8_AUTHORIZATION.json")
    isa = _read_json(CANARY_DIR / "Q8_ISA_CIRCUIT_MANIFEST.json")
    budget = _read_json(CANARY_DIR / "Q8_PHYSICAL_CANARY_BUDGET.json")
    stored_calibration = _read_json(CANARY_DIR / "Q8_MARRAKESH_CALIBRATION.json")
    current_calibration = _read_json(
        execution_dir / "Q8_MARRAKESH_CALIBRATION_CURRENT.json"
    )
    source_manifest = _read_json(MODEL_DIR / "Q8_MODEL_MANIFEST.json")
    readout_manifest = _read_json(RECOVERY_DIR / "Q8_READOUT_MANIFEST.json")
    feature_manifest = _read_json(RECOVERY_DIR / "Q8_FEATURE_MANIFEST.json")
    ledger = [
        json.loads(line)
        for line in (execution_dir / "submission_ledger.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    events = [
        json.loads(line)
        for line in (execution_dir / "execution_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    checks: list[tuple[str, bool, str]] = []

    def record(name: str, passed: bool, details: str) -> None:
        checks.append((name, passed, details))
        if not passed:
            raise ValueError(f"Audit check failed: {name}: {details}")

    record("job_id", metadata.get("job_id") == JOB_ID, str(metadata.get("job_id")))
    record("final_status", metadata.get("job_status") == "DONE", str(metadata.get("job_status")))
    record(
        "backend_instance",
        metadata.get("backend") == BACKEND and metadata.get("instance") == INSTANCE,
        f"{metadata.get('backend')}/{metadata.get('instance')}",
    )
    record(
        "campaign_counts",
        metadata.get("pub_count") == N_PUBS
        and metadata.get("shots_per_pub") == SHOTS
        and metadata.get("total_shots") == N_PUBS * SHOTS,
        f"{metadata.get('pub_count')} PUBs, {metadata.get('shots_per_pub')} shots/PUB",
    )
    record(
        "frozen_model",
        metadata.get("model_id") == MODEL_ID
        and isa.get("model_id") == MODEL_ID
        and metadata.get("layout") == LAYOUT,
        str(metadata.get("model_id")),
    )
    record(
        "single_job_ledger",
        sum(event.get("event") == "SUBMISSION_INTENT" for event in ledger) == 1
        and sum(event.get("event") == "JOB_ACCEPTED" for event in ledger) == 1
        and sum(event.get("event") == "RESULTS_PERSISTED" for event in ledger) == 1
        and not any(event.get("event") == "SUBMISSION_UNKNOWN" for event in ledger),
        "one accepted job, one persisted result, no ambiguous state",
    )

    hash_audit = _verify_source_hashes(
        execution_dir,
        metadata,
        preflight,
        isa,
        budget,
        stored_calibration,
        current_calibration,
        readout_manifest,
        feature_manifest,
        source_manifest,
    )
    record("artifact_hashes", True, f"{len(hash_audit['hashes_verified'])} frozen source hashes match")
    record(
        "mps_sampling_provenance",
        hash_audit["mps_sampling"]["standard_error_applicable"],
        (
            f"{hash_audit['mps_sampling']['backend']}; "
            f"{hash_audit['mps_sampling']['shots_per_circuit']} sampled shots; "
            f"validation seed {hash_audit['mps_sampling']['validation_seed']}"
        ),
    )
    mps_features, validation_angles = _load_and_verify_feature_archive(feature_manifest)
    with (execution_dir / "Q8_QPU_VS_MPS_FEATURES.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        original_rows = list(csv.DictReader(stream))
    feature_rows, vectors, diagnostics = _audit_pub_data(
        execution_dir,
        isa,
        budget,
        mps_features,
        validation_angles,
        hash_audit["trained_theta"],
        original_rows,
        ledger,
    )
    record(
        "raw_counts_and_mapping",
        len(feature_rows) == 585 and diagnostics["observed_shots_total"] == 4992,
        "39 unique PUBs with 15 features each; 128 counts each; no missing/duplicate vectors; QPY cbit mapping, reconstructed expectations, and logical/ISA unitary equivalence match",
    )
    record(
        "execution_time_order",
        metadata["submitted_at_utc"] <= metadata["completed_at_utc"],
        f"{metadata['submitted_at_utc']} to {metadata['completed_at_utc']}",
    )
    summary = _summarize_features(feature_rows)

    inventory = []
    for path in sorted(item for item in execution_dir.rglob("*") if item.is_file()):
        inventory.append(
            {
                "path": str(path.relative_to(execution_dir)),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    integrity = {
        "job_id": JOB_ID,
        "execution_directory": str(execution_dir),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inventory_hash_scope": (
            "Source artifact hashes are checked against frozen manifests/execution metadata; "
            "QPY hashes are checked against the ISA manifest and ledger. Raw-count file hashes "
            "are captured at audit time because no prior authenticated hash for those files "
            "was found in execution metadata."
        ),
        "source_artifact_hashes": hash_audit["hashes_verified"],
        "current_calibration_snapshot_sha256": hash_audit[
            "current_calibration_snapshot_sha256"
        ],
        "checks": [
            {"name": name, "passed": passed, "details": details}
            for name, passed, details in checks
        ],
        "execution_file_inventory": inventory,
        "qpy_hashes": [
            {
                "circuit_id": entry["circuit_id"],
                "qpy_file": entry["qpy_file"],
                "sha256": entry["qpy_sha256"],
            }
            for entry in isa["transpilation"]["compiled_circuits"]
        ],
    }

    POSTMORTEM_ROOT.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = POSTMORTEM_ROOT / f"postmortem_{run_stamp}_{uuid.uuid4().hex[:8]}"
    output_dir.mkdir(exist_ok=False)
    derived_fields = [
        "qpu_standard_error",
        "qpu_ci95_low",
        "qpu_ci95_high",
        "mps_standard_error",
        "difference_standard_error_independent_shots",
        "difference_ci95_low",
        "difference_ci95_high",
        "absolute_relative_difference",
        "difference_z_score_approx",
        "within_combined_normal_95_interval",
    ]
    output_rows = []
    for row in feature_rows:
        output_rows.append(
            {
                **row,
                **{
                    key: (
                        ""
                        if row[key] is None
                        else row[key]
                    )
                    for key in derived_fields
                },
            }
        )
    _write_csv_new(output_dir / "Q8_RECONSTRUCTED_FEATURES.csv", output_rows)
    _write_csv_new(output_dir / "Q8_FEATURE_VECTORS.csv", vectors)
    _write_json_new(
        output_dir / "Q8_POSTMORTEM_SUMMARY.json",
        {
            "job_id": JOB_ID,
            "execution_directory": str(execution_dir),
            "summary": summary,
            "raw_distribution_diagnostics": diagnostics,
            "measurement_uncertainty": {
                "shots_per_sample": SHOTS,
                "standard_error": "sqrt((1 - expectation^2) / shots)",
                "normal_95_multiplier": Z_95,
                "mps_sampling_provenance": hash_audit["mps_sampling"],
                "difference_assumption": (
                    "Assumed independent QPU and MPS acquisitions; joint covariance "
                    "cannot be checked from stored artifacts."
                ),
                "within_pub_feature_dependence": (
                    "The 8 single-qubit and 7 adjacent-pair estimates use the same "
                    "128 bitstrings and are correlated; intervals are marginal."
                ),
                "interval_interpretation": (
                    "Approximate descriptive normal intervals; not confirmatory and "
                    "not adjusted for multiplicity or feature covariance."
                ),
            },
            "accuracy_computed": False,
            "test_accessed": False,
        },
    )
    _write_json_new(output_dir / "Q8_POSTMORTEM_INTEGRITY.json", integrity)
    report = _markdown_report(
        execution_dir,
        output_dir,
        metadata,
        authorization,
        preflight,
        {"checks": checks, "mps_sampling": hash_audit["mps_sampling"]},
        summary,
        inventory,
    )
    with (output_dir / "Q8_PHYSICAL_CANARY_POSTMORTEM.md").open(
        "x", encoding="utf-8"
    ) as stream:
        stream.write(report)
    print(f"Offline audit passed: {output_dir}")
    print(f"Job: {JOB_ID}; status: {metadata['job_status']}")
    print(f"PUBs: {diagnostics['pub_count']}; observed shots: {diagnostics['observed_shots_total']}")
    print(
        "MAE/RMSE: "
        f"{summary['overall']['mae']:.5f}/{summary['overall']['rmse']:.5f}; "
        f"Pearson: {summary['overall']['pearson_correlation_across_585_observables']:.5f}"
    )
    return output_dir


if __name__ == "__main__":
    audit()
