"""Prepare Q8/Q12/Q16 Marrakesh campaigns without creating Runtime jobs."""

from __future__ import annotations

import csv
import hashlib
import heapq
import json
import math
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import qiskit
import qiskit_ibm_runtime
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime import QiskitRuntimeService

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    N_CLASSES,
    _head_probabilities,
    _metrics,
    build_reupload_circuit,
)
from scripts.train_qnim_q8_hw_v1 import (  # noqa: E402
    _array_sha256,
    _sha256_file,
    _transform,
)
from src.ibm_credentials import get_ibm_quantum_token  # noqa: E402
from src.infrastructure.qiskit_vqc_trainer import (  # noqa: E402
    _append_logical_measurements,
)

BASE_DIR = ROOT / "results" / "hardware_research" / "qnim_v2_real_qpu"
DATASET_DIR = ROOT / "results" / "scaling_study" / "qnim_q1_6_dataset_v2_pca64"
SCREENING_DIR = BASE_DIR / "q8_scaling" / "fast_screening"
OUTPUT_DIR = BASE_DIR / "physical_scaling" / "q8_q12_q16"
BACKEND_NAME = "ibm_marrakesh"
INSTANCE_NAME = "open-instance"
CANARY_JOB_ID = "dc4q82lhdvas73bq5m20"
SELECTION_SEED = 20261127
TRANSPILE_SEED = 20261127
SHOTS = 128
EXAMPLES_PER_CLASS = 20
READOUT_BASES = ("Z", "X", "Y")
MODEL_SPECS = (
    ("Q8_50", "Q8_50_frozen", 8, 50, 0.0800),
    ("Q12_50", "Q12_50", 12, 50, 76 / 650),
    ("Q16_50", "Q16_50", 16, 50, 82 / 650),
)
N_EXAMPLES = N_CLASSES * EXAMPLES_PER_CLASS
PUBS_PER_MODEL = N_EXAMPLES * len(READOUT_BASES)
TOTAL_PUBS = PUBS_PER_MODEL * len(MODEL_SPECS)
TOTAL_SHOTS = TOTAL_PUBS * SHOTS
IBM_MAX_EXECUTIONS_PER_JOB = 10_000_000
IBM_MAX_LOW_LEVEL_INSTRUCTIONS_PER_QUBIT = 26_800_000
IBM_MAX_RZ_PER_CIRCUIT = 30_000_000
IBM_MAX_SX_PER_CIRCUIT = 20_000_000
IBM_MAX_TWO_QUBIT_GATES_PER_CIRCUIT = 5_000_000
TRANSPILE_BATCH_SIZE = 25
LAYOUT_BEAM_WIDTH = 50_000


def _write_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _array_hash(value: np.ndarray) -> str:
    return _array_sha256(np.asarray(value))


def _load_dataset_and_models() -> tuple[
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    dataset_manifest_path = DATASET_DIR / "dataset_manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_id") != "QNIM_Q1_6_DATASET_V2_PCA64":
        raise ValueError("Unexpected validation dataset")
    if dataset_manifest.get("status") != "immutable_complete":
        raise ValueError("V2 dataset is not marked immutable_complete")
    dataset_hashes = dataset_manifest.get("file_sha256", {})
    for name in ("X_train_raw.npy", "y_train.npy", "X_val_raw.npy", "y_val.npy"):
        if _sha256_file(DATASET_DIR / name) != dataset_hashes.get(name):
            raise ValueError(f"Dataset hash mismatch: {name}")
    X_validation = np.load(DATASET_DIR / "X_val_raw.npy", allow_pickle=False)
    y_validation = np.load(DATASET_DIR / "y_val.npy", allow_pickle=False)
    if X_validation.shape != (650, 16_384) or y_validation.shape != (650,):
        raise ValueError("Unexpected V2 validation array shapes")
    if not np.isfinite(X_validation).all():
        raise ValueError("Validation features contain non-finite values")
    if not np.array_equal(np.bincount(y_validation, minlength=N_CLASSES), [50] * 13):
        raise ValueError("V2 validation is not balanced at 50 examples per class")

    screening_integrity_path = SCREENING_DIR / "QNIM_FAST_SCALING_INTEGRITY.json"
    screening_integrity = json.loads(
        screening_integrity_path.read_text(encoding="utf-8")
    )
    screening_metrics = list(
        csv.DictReader(
            (SCREENING_DIR / "QNIM_FAST_SCALING_METRICS.csv").open(
                encoding="utf-8-sig"
            )
        )
    )
    aer_predictions = list(
        csv.DictReader(
            (SCREENING_DIR / "QNIM_FAST_SCALING_PREDICTIONS.csv").open(
                encoding="utf-8-sig"
            )
        )
    )
    if screening_integrity.get("dataset_manifest_sha256") != _sha256_file(
        dataset_manifest_path
    ):
        raise ValueError("Aer screening uses a different V2 dataset manifest")
    metric_by_id = {row["model_id"]: row for row in screening_metrics}
    prediction_by_model_row = {
        (row["model_id"], int(row["validation_row"])): row
        for row in aer_predictions
    }

    original_q8_manifest_path = BASE_DIR / "q8_first_hardware" / "Q8_MODEL_MANIFEST.json"
    original_q8_manifest = json.loads(
        original_q8_manifest_path.read_text(encoding="utf-8")
    )
    models = []
    expected_shapes = {
        8: {
            "pca_mean": (16_384,), "pca_components": (8, 16_384),
            "scaler_mean": (8,), "scaler_scale": (8,), "theta": (48,),
            "W1": (6, 45), "b1": (6,), "W2": (13, 6), "b2": (13,),
        },
        12: {
            "pca_mean": (16_384,), "pca_components": (12, 16_384),
            "scaler_mean": (12,), "scaler_scale": (12,), "theta": (72,),
            "W1": (4, 69), "b1": (4,), "W2": (13, 4), "b2": (13,),
        },
        16: {
            "pca_mean": (16_384,), "pca_components": (16, 16_384),
            "scaler_mean": (16,), "scaler_scale": (16,), "theta": (96,),
            "W1": (3, 93), "b1": (3,), "W2": (13, 3), "b2": (13,),
        },
    }
    for model_id, checkpoint_id, n_qubits, steps, expected_accuracy in MODEL_SPECS:
        checkpoint_dir = SCREENING_DIR / "checkpoints" / checkpoint_id
        manifest_path = checkpoint_dir / "checkpoint_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint_path = checkpoint_dir / "model_state.npz"
        expected_hash = screening_integrity["new_checkpoint_sha256"][checkpoint_id]
        if _sha256_file(checkpoint_path) != expected_hash:
            raise ValueError(f"{model_id} checkpoint hash differs from screening integrity")
        if manifest.get("checkpoint_sha256") != expected_hash:
            raise ValueError(f"{model_id} checkpoint manifest hash mismatch")
        if model_id == "Q8_50":
            source_state = (
                BASE_DIR / "q8_first_hardware" / original_q8_manifest["model_state_file"]
            )
            if _sha256_file(source_state) != screening_integrity["frozen_q8_state_sha256"]:
                raise ValueError("Original frozen Q8 source checkpoint hash mismatch")
            if _sha256_file(source_state) != _sha256_file(checkpoint_path):
                raise ValueError("Prepared Q8-50 copy differs from the original frozen checkpoint")
            if original_q8_manifest["seed"] != 42 or original_q8_manifest["training"]["steps"] != 50:
                raise ValueError("Original Q8 checkpoint is not the seed-42 50-step model")
        elif (
            manifest.get("seed") != 42
            or manifest.get("spsa_steps") != steps
            or manifest.get("qubits") != n_qubits
            or manifest.get("test_accessed") is not False
        ):
            raise ValueError(f"{model_id} checkpoint metadata is inconsistent")

        with np.load(checkpoint_path, allow_pickle=False) as archive:
            state = {name: archive[name].copy() for name in archive.files}
        component_hashes = (
            original_q8_manifest["component_sha256"]
            if model_id == "Q8_50"
            else manifest.get("component_sha256", {})
        )
        for name, shape in expected_shapes[n_qubits].items():
            if name not in state or state[name].shape != shape:
                raise ValueError(f"{model_id} has invalid {name} dimensions")
            if _array_hash(state[name]) != component_hashes.get(name):
                raise ValueError(f"{model_id} {name} array hash mismatch")
        metric = metric_by_id.get(checkpoint_id)
        if metric is None or not math.isclose(
            float(metric["accuracy"]), expected_accuracy, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"{model_id} does not match the recorded Aer reference")
        models.append(
            {
                "model_id": model_id,
                "checkpoint_id": checkpoint_id,
                "n_qubits": n_qubits,
                "steps": steps,
                "state": state,
                "state_sha256": _sha256_file(checkpoint_path),
                "component_sha256": {
                    name: _array_hash(state[name]) for name in state
                },
                "checkpoint_manifest_sha256": _sha256_file(manifest_path),
                "aer_full_validation_accuracy": float(metric["accuracy"]),
                "aer_full_validation_balanced_accuracy": float(
                    metric["balanced_accuracy"]
                ),
                "predictions_lookup": prediction_by_model_row,
            }
        )

    if len(models) != 3:
        raise RuntimeError("Expected exactly Q8-50, Q12-50, and Q16-50")
    return X_validation, y_validation.astype(np.int64), models, dataset_manifest, screening_integrity


def _select_validation_rows(labels: np.ndarray) -> list[int]:
    rng = np.random.default_rng(SELECTION_SEED)
    selected = []
    for class_id in range(N_CLASSES):
        class_rows = np.flatnonzero(labels == class_id)
        selected.extend(
            int(row) for row in rng.choice(class_rows, EXAMPLES_PER_CLASS, replace=False)
        )
    rows = sorted(selected)
    selected_labels = labels[rows]
    if len(rows) != N_EXAMPLES or len(set(rows)) != N_EXAMPLES:
        raise RuntimeError("Validation selection contains duplicates or omissions")
    if not np.array_equal(
        np.bincount(selected_labels, minlength=N_CLASSES),
        np.full(N_CLASSES, EXAMPLES_PER_CLASS),
    ):
        raise RuntimeError("Validation selection is not 20 examples per class")
    return rows


def _current_target_snapshot(backend: Any) -> dict[str, Any]:
    status = backend.status()
    target = backend.target
    properties = backend.properties()
    if target is None or properties is None:
        raise RuntimeError("Marrakesh Target or calibration properties unavailable")
    target_instructions = []
    for index, (operation, qargs) in enumerate(target.instructions):
        props = target.instruction_properties(index)
        target_instructions.append(
            {
                "name": str(operation.name),
                "qubits": None if qargs is None else [int(q) for q in qargs],
                "duration_seconds": (
                    None if props is None or props.duration is None else float(props.duration)
                ),
                "error": None if props is None or props.error is None else float(props.error),
            }
        )
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": {
            "name": str(backend.name),
            "num_qubits": int(backend.num_qubits),
            "operational": bool(status.operational),
            "pending_jobs": int(status.pending_jobs),
            "status_message": str(status.status_msg),
            "calibration_last_update": str(properties.last_update_date),
            "default_rep_delay_seconds": float(backend.default_rep_delay),
        },
        "coupling_edges": [
            [int(a), int(b)] for a, b in backend.coupling_map.get_edges()
        ],
        "target_operation_names": sorted(str(name) for name in target.operation_names),
        "target_instructions": target_instructions,
        "qubit_calibrations": [
            {
                "qubit": index,
                "parameters": [
                    {
                        "name": str(parameter.name),
                        "value": float(parameter.value),
                        "unit": str(parameter.unit),
                        "date": str(parameter.date),
                    }
                    for parameter in parameters
                ],
            }
            for index, parameters in enumerate(properties.qubits)
        ],
        "gate_calibrations": [
            {
                "gate": str(gate.gate),
                "qubits": [int(q) for q in gate.qubits],
                "parameters": [
                    {
                        "name": str(parameter.name),
                        "value": float(parameter.value),
                        "unit": str(parameter.unit),
                        "date": str(parameter.date),
                    }
                    for parameter in gate.parameters
                ],
            }
            for gate in properties.gates
        ],
        "software": {
            "qiskit": qiskit.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
        },
        "secrets_included": False,
        "sampler_initialized": False,
        "jobs_submitted": False,
    }


def _seconds(value: float, unit: str) -> float:
    normalized = unit.strip().casefold()
    if normalized in ("s", "sec", "second", "seconds"):
        return value
    if normalized in ("us", "µs", "microsecond", "microseconds"):
        return value * 1e-6
    if normalized in ("ns", "nanosecond", "nanoseconds"):
        return value * 1e-9
    if normalized in ("ms", "millisecond", "milliseconds"):
        return value * 1e-3
    raise ValueError(f"Unrecognized calibration time unit: {unit}")


def _calibration_maps(
    backend: Any,
) -> tuple[dict[int, dict[str, float]], dict[tuple[int, int], dict[str, float]]]:
    target = backend.target
    properties = backend.properties()
    qubits: dict[int, dict[str, float]] = {}
    for q, params in enumerate(properties.qubits):
        values = {str(param.name): param for param in params}
        needed = ("readout_error", "T1", "T2")
        if not all(name in values for name in needed):
            continue
        qubits[q] = {
            "readout_error": float(values["readout_error"].value),
            "T1_seconds": _seconds(float(values["T1"].value), str(values["T1"].unit)),
            "T2_seconds": _seconds(float(values["T2"].value), str(values["T2"].unit)),
        }

    sx: dict[int, dict[str, float]] = {}
    cz_items: dict[tuple[int, int], list[dict[str, float]]] = defaultdict(list)
    for index, (operation, qargs) in enumerate(target.instructions):
        if qargs is None:
            continue
        props = target.instruction_properties(index)
        if props is None or props.duration is None or props.error is None:
            continue
        qargs = tuple(int(q) for q in qargs)
        entry = {"duration_seconds": float(props.duration), "error": float(props.error)}
        if operation.name.casefold() == "sx" and len(qargs) == 1:
            sx[qargs[0]] = entry
        elif operation.name.casefold() == "cz" and len(qargs) == 2:
            cz_items[tuple(sorted(qargs))].append(entry)
    if len(sx) < backend.num_qubits:
        raise RuntimeError("Current Target is missing SX calibration duration/error")
    cz = {
        edge: min(entries, key=lambda value: value["error"])
        for edge, entries in cz_items.items()
        if entries
    }
    qubits = {
        q: {**values, "sx_error": sx[q]["error"], "sx_duration_seconds": sx[q]["duration_seconds"]}
        for q, values in qubits.items()
        if q in sx
    }
    return qubits, cz


def _check_calibration(
    model_meta: dict[str, Any],
    qubits: dict[int, dict[str, float]],
    cz: dict[tuple[int, int], dict[str, float]],
) -> None:
    layout = model_meta["physical_layout"]
    for physical in layout:
        values = qubits.get(physical)
        if values is None:
            raise RuntimeError(f"Current calibration is missing qubit {physical}")
        if (
            not math.isfinite(values["readout_error"])
            or not math.isfinite(values["sx_error"])
            or not math.isfinite(values["T1_seconds"])
            or not math.isfinite(values["T2_seconds"])
            or not 0 <= values["readout_error"] < 1
            or not 0 <= values["sx_error"] < 1
            or values["T1_seconds"] <= 0
            or values["T2_seconds"] <= 0
        ):
            raise RuntimeError(f"Current calibration is incompatible at qubit {physical}")
    for left, right in zip(layout, layout[1:]):
        edge = tuple(sorted((left, right)))
        values = cz.get(edge)
        if (
            values is None
            or not math.isfinite(values["error"])
            or not 0 <= values["error"] < 1
            or not math.isfinite(values["duration_seconds"])
            or values["duration_seconds"] <= 0
        ):
            raise RuntimeError(f"Current calibration is incompatible at CZ edge {edge}")


def _layout_components(
    path: tuple[int, ...],
    qubits: dict[int, dict[str, float]],
    cz: dict[tuple[int, int], dict[str, float]],
    sizes: tuple[int, ...] = (8, 12, 16),
) -> dict[str, float]:
    def neglog(error: float) -> float:
        if not 0 <= error < 1:
            raise ValueError("Calibration error must be in [0, 1)")
        return -math.log1p(-error)

    total_score = 0.0
    readout_error_sum = 0.0
    cz_error_sum = 0.0
    sx_error_sum = 0.0
    t1_sum = 0.0
    t2_sum = 0.0
    duration_sum = 0.0
    for n_qubits in sizes:
        model_score = 0.0
        for q in path[:n_qubits]:
            values = qubits[q]
            sx_count_across_bases = 38.0
            ro_error = values["readout_error"]
            sx_error = values["sx_error"]
            readout_error_sum += ro_error
            sx_error_sum += sx_error
            model_score += 3.0 * neglog(ro_error)
            model_score += sx_count_across_bases * neglog(sx_error)
            sx_time = sx_count_across_bases * values["sx_duration_seconds"]
            model_score += sx_time * (
                1.0 / values["T1_seconds"] + 1.0 / values["T2_seconds"]
            )
            duration_sum += sx_time
            t1_sum += values["T1_seconds"]
            t2_sum += values["T2_seconds"]
        for left, right in zip(path[:n_qubits], path[1:n_qubits]):
            edge = tuple(sorted((left, right)))
            if edge not in cz:
                return {"score": math.inf}
            values = cz[edge]
            cz_error_sum += values["error"]
            cz_uses = 9.0
            model_score += cz_uses * neglog(values["error"])
            duration = cz_uses * values["duration_seconds"]
            coherence_rate = 0.5 * sum(
                1.0 / qubits[q][key]
                for q in (left, right)
                for key in ("T1_seconds", "T2_seconds")
            )
            model_score += duration * coherence_rate
            duration_sum += duration
        total_score += model_score / len(sizes)
    return {
        "score": total_score,
        "readout_error_sum_over_prefixes": readout_error_sum,
        "cz_error_sum_over_prefixes": cz_error_sum,
        "sx_error_sum_over_prefixes": sx_error_sum,
        "mean_T1_seconds_over_prefixes": t1_sum / sum(sizes),
        "mean_T2_seconds_over_prefixes": t2_sum / sum(sizes),
        "estimated_active_gate_duration_seconds_over_prefixes": duration_sum,
    }


def _choose_nested_layout(
    backend: Any,
    qubits: dict[int, dict[str, float]],
    cz: dict[tuple[int, int], dict[str, float]],
    sizes: tuple[int, ...] = (8, 12, 16),
    fixed_prefix: tuple[int, ...] = (),
    beam_width: int | None = None,
) -> dict[str, Any]:
    if not sizes or tuple(sorted(set(sizes))) != sizes:
        raise ValueError("Layout sizes must be non-empty, unique, and ascending")
    if sizes[0] < 1 or sizes[-1] > backend.num_qubits:
        raise ValueError("Requested layout size exceeds the backend register")

    def valid_error(value: float) -> bool:
        return math.isfinite(value) and 0 <= value < 1

    def valid_duration(value: float) -> bool:
        return math.isfinite(value) and value > 0

    adjacency: dict[int, set[int]] = defaultdict(set)
    for left, right in backend.coupling_map.get_edges():
        edge = tuple(sorted((int(left), int(right))))
        calibration = cz.get(edge)
        if (
            calibration is None
            or not valid_error(calibration["error"])
            or not valid_duration(calibration["duration_seconds"])
        ):
            continue
        adjacency[int(left)].add(int(right))
        adjacency[int(right)].add(int(left))
    usable = {
        q
        for q, values in qubits.items()
        if valid_error(values["readout_error"])
        and valid_error(values["sx_error"])
        and valid_duration(values["sx_duration_seconds"])
        and math.isfinite(values["T1_seconds"])
        and values["T1_seconds"] > 0
        and math.isfinite(values["T2_seconds"])
        and values["T2_seconds"] > 0
    }
    for q in range(backend.num_qubits):
        if q not in usable:
            adjacency.pop(q, None)

    def node_cost(q: int) -> float:
        qdata = qubits[q]
        return (
            3.0 * -math.log1p(-qdata["readout_error"])
            + 38.0 * -math.log1p(-qdata["sx_error"])
            + 38.0 * qdata["sx_duration_seconds"]
            * (1.0 / qdata["T1_seconds"] + 1.0 / qdata["T2_seconds"])
        )

    def edge_cost(left: int, right: int) -> float:
        cdata = cz[tuple(sorted((left, right)))]
        coherence = 0.5 * sum(
            1.0 / qubits[node][key]
            for node in (left, right)
            for key in ("T1_seconds", "T2_seconds")
        )
        return 9.0 * (
            -math.log1p(-cdata["error"])
            + cdata["duration_seconds"] * coherence
        )

    def node_weight(position: int) -> float:
        return float(sum(size > position for size in sizes))

    def edge_weight(position: int) -> float:
        return float(sum(size > position + 1 for size in sizes))

    normalized_beam_width = (
        LAYOUT_BEAM_WIDTH if beam_width is None else beam_width
    )
    if normalized_beam_width < 1:
        raise ValueError("Layout beam width must be positive")

    if fixed_prefix:
        if (
            len(fixed_prefix) > sizes[-1]
            or len(set(fixed_prefix)) != len(fixed_prefix)
            or any(q not in usable for q in fixed_prefix)
            or any(
                right not in adjacency[left]
                for left, right in zip(fixed_prefix, fixed_prefix[1:])
            )
        ):
            raise RuntimeError("Fixed layout prefix is not currently calibrated and connected")
        initial_score = sum(
            (
                node_weight(position) * node_cost(q)
                + (
                    edge_weight(position - 1)
                    * edge_cost(fixed_prefix[position - 1], q)
                    if position
                    else 0.0
                )
            )
            / len(sizes)
            for position, q in enumerate(fixed_prefix)
        )
        beam: list[tuple[float, tuple[int, ...]]] = [
            (initial_score, fixed_prefix)
        ]
    else:
        beam = [
            (node_weight(0) * node_cost(q) / len(sizes), (q,))
            for q in sorted(usable)
        ]

    for position in range(len(beam[0][1]), sizes[-1]):
        expanded: list[tuple[float, tuple[int, ...]]] = []
        for score, path in beam:
            previous = path[-1]
            for q in adjacency[previous] & usable:
                if q in path:
                    continue
                edge = tuple(sorted((previous, q)))
                if edge not in cz:
                    continue
                increment = (
                    node_weight(position) * node_cost(q)
                    + edge_weight(position - 1) * edge_cost(previous, q)
                ) / len(sizes)
                expanded.append((score + increment, path + (q,)))
        if not expanded:
            raise RuntimeError(f"No connected calibrated path of length {position + 1}")
        beam = heapq.nsmallest(
            normalized_beam_width, expanded, key=lambda item: item[0]
        )

    ranked = []
    for _, path in beam:
        components = _layout_components(path, qubits, cz, sizes=sizes)
        if math.isfinite(components["score"]):
            ranked.append({**components, "layout": list(path)})
    ranked.sort(key=lambda item: (item["score"], item["layout"]))
    if not ranked:
        raise RuntimeError(f"No nested connected calibrated layout for {sizes}")
    selected = ranked[0]["layout"]
    for n_qubits in sizes:
        prefix = selected[:n_qubits]
        if any(tuple(sorted(edge)) not in cz for edge in zip(prefix, prefix[1:])):
            raise RuntimeError(f"Selected Q{n_qubits} prefix is not CZ-connected")
    return {
        "selected_16_qubit_path": selected[:16],
        "selected_path": selected,
        "layouts": {
            f"Q{n}": selected[:n] for n in sizes
        },
        "nested": True,
        "search": {
            "method": "beam search over connected paths, calibration-weighted",
            "beam_width": normalized_beam_width,
            "sizes": list(sizes),
            "fixed_prefix": list(fixed_prefix),
            "retained_complete_paths": len(ranked),
            "top_candidates": ranked[:10],
            "excluded_invalid_calibration_qubits": sorted(
                set(range(backend.num_qubits)) - usable
            ),
            "excluded_invalid_calibration_cz_edges": [
                list(edge)
                for edge, values in sorted(cz.items())
                if not valid_error(values["error"])
                or not valid_duration(values["duration_seconds"])
            ],
            "score_note": (
                "Proxy adds negative-log readout/SX/CZ calibration errors and "
                "duration/T1/T2 coherence terms; fixed expected gate counts "
                "(38 SX and 9 CZ uses per physical qubit/edge over Z/X/Y). "
                "Not a predicted circuit fidelity."
            ),
        },
    }


def _connect_runtime() -> QiskitRuntimeService:
    token = get_ibm_quantum_token()
    if not token:
        raise RuntimeError("IBM token unavailable for read-only preflight")
    try:
        return QiskitRuntimeService(
            channel="ibm_quantum_platform",
            token=token,
            instance=INSTANCE_NAME,
        )
    finally:
        del token


def _runtime_preflight(
    service: QiskitRuntimeService, backend: Any
) -> dict[str, Any]:
    status = backend.status()
    if str(backend.name) != BACKEND_NAME:
        raise RuntimeError("Runtime returned the wrong backend")
    usage = service.usage()
    pending = service.jobs(
        limit=None,
        backend_name=BACKEND_NAME,
        pending=True,
        descending=True,
    )
    canary = service.job(CANARY_JOB_ID)
    canary_status = str(canary.status())
    canary_usage = float(canary.usage())
    try:
        canary_ru_usage = canary.usage(resource_units=True)
        canary_ru_call = {"available": True, "value": canary_ru_usage}
    except TypeError as exc:
        canary_ru_call = {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    canary_estimation = getattr(canary, "usage_estimation", None)
    if callable(canary_estimation):
        canary_estimation = canary_estimation()
    canary_metrics = canary.metrics()
    canary_budget_path = (
        BASE_DIR / "q8_first_physical_canary" / "Q8_PHYSICAL_CANARY_BUDGET.json"
    )
    canary_budget = json.loads(canary_budget_path.read_text(encoding="utf-8"))
    if canary_status != "JobStatus.DONE" and canary_status != "DONE":
        raise RuntimeError(f"Canary job is not complete: {canary_status}")
    if canary_budget.get("total_shots") != 4_992:
        raise ValueError("Canary archive does not describe the 4,992-shot job")
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": {
            "name": str(backend.name),
            "operational": bool(status.operational),
            "status_message": str(status.status_msg),
            "pending_jobs_reported_by_backend": int(status.pending_jobs),
            "pending_jobs_returned_by_service": len(pending),
            "pending_job_ids_and_statuses": [
                {"job_id": item.job_id(), "status": str(item.status())}
                for item in pending
            ],
        },
        "instance": INSTANCE_NAME,
        "account_usage": {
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
        | {
            "usage_remaining_ru": (
                None
                if usage.get("usage_limit_ru") is None
                or usage.get("usage_consumed_ru") is None
                else float(usage["usage_limit_ru"]) - float(usage["usage_consumed_ru"])
            )
        },
        "canary": {
            "job_id": CANARY_JOB_ID,
            "status": canary_status,
            "pubs": canary_budget["measurement_circuits"],
            "shots": canary_budget["total_shots"],
            "job_usage_seconds": canary_usage,
            "job_usage_resource_units_call": canary_ru_call,
            "job_usage_estimation": canary_estimation,
            "job_metrics_usage": canary_metrics.get("usage"),
            "job_metrics_keys": sorted(canary_metrics),
            "archived_layout": canary_budget.get("initial_layout"),
        },
        "runtime_api": {
            "qiskit_ibm_runtime_version": qiskit_ibm_runtime.__version__,
            "service_usage_estimation_method_available": callable(
                getattr(type(service), "usage_estimation", None)
            ),
            "job_usage_estimation_available": hasattr(type(canary), "usage_estimation"),
            "job_usage_resource_units_keyword_supported": canary_ru_call["available"],
        },
    }


def _select_examples(
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    models: list[dict[str, Any]],
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    selected_rows = _select_validation_rows(y_validation)
    prediction_rows = []
    model_stats = {}
    all_features_csv = list(
        csv.DictReader(
            (SCREENING_DIR / "QNIM_FAST_SCALING_PREDICTIONS.csv").open(
                encoding="utf-8-sig"
            )
        )
    )
    for model in models:
        n_qubits = model["n_qubits"]
        state = model["state"]
        _, selected_angles = _transform(
            X_validation[selected_rows],
            state["pca_mean"],
            state["pca_components"],
            state["scaler_mean"],
            state["scaler_scale"],
        )
        model_rows = {
            int(row["validation_row"]): row
            for row in all_features_csv
            if row["model_id"] == model["checkpoint_id"]
        }
        probs = []
        selected_labels = y_validation[selected_rows]
        for index, row_index in enumerate(selected_rows):
            baseline = model_rows[row_index]
            if int(baseline["true_label"]) != int(y_validation[row_index]):
                raise ValueError("Aer prediction labels do not match selected validation rows")
            probabilities = np.asarray(
                [float(baseline[f"probability_class_{c:02d}"]) for c in range(N_CLASSES)]
            )
            probs.append(probabilities)
            prediction_rows.append(
                {
                    "model_id": model["model_id"],
                    "example_id": f"val_{row_index:04d}",
                    "validation_row": row_index,
                    "true_label": int(y_validation[row_index]),
                    "aer_predicted_label": int(baseline["predicted_label"]),
                    "aer_correct": baseline["correct"],
                    "aer_true_label_probability": float(
                        baseline["true_label_probability"]
                    ),
                    "physical_status": "NOT_SUBMITTED",
                    **{
                        f"aer_probability_class_{c:02d}": float(probabilities[c])
                        for c in range(N_CLASSES)
                    },
                }
            )
        probabilities = np.asarray(probs)
        if selected_angles.shape != (N_EXAMPLES, n_qubits):
            raise RuntimeError(f"Q{n_qubits} transformed inputs have wrong shape")
        reconstructed = _head_probabilities(
            np.asarray(
                [
                    # The archived Aer feature vectors are the authoritative
                    # reference; this field is retained for dimension checks.
                    np.zeros(6 * n_qubits - 3, dtype=np.float64)
                ]
            ),
            tuple(state[key] for key in ("W1", "b1", "W2", "b2")),
        )
        if reconstructed.shape != (1, N_CLASSES):
            raise RuntimeError("Frozen readout output shape is invalid")
        model_stats[model["model_id"]] = {
            "examples": N_EXAMPLES,
            "examples_per_class": EXAMPLES_PER_CLASS,
            "aer_subset_metrics": _metrics(selected_labels, probabilities),
            "aer_full_validation_accuracy": model["aer_full_validation_accuracy"],
            "aer_full_validation_balanced_accuracy": model[
                "aer_full_validation_balanced_accuracy"
            ],
            "logical_qubits": n_qubits,
            "readout_features_per_example": 6 * n_qubits - 3,
            "selected_angles_sha256": _array_hash(selected_angles),
        }
    return selected_rows, prediction_rows, model_stats


def _logicalized(
    circuit: QuantumCircuit,
    final_layout: list[int],
    n_qubits: int,
) -> QuantumCircuit:
    physical_to_logical = {
        physical: logical for logical, physical in enumerate(final_layout)
    }
    logical = QuantumCircuit(n_qubits)
    logical.global_phase = circuit.global_phase
    for item in circuit.data:
        if item.operation.name in ("barrier", "measure"):
            continue
        qargs = [
            logical.qubits[
                physical_to_logical[circuit.find_bit(qubit).index]
            ]
            for qubit in item.qubits
        ]
        if item.clbits:
            raise RuntimeError("Unexpected classical operation in unitary circuit")
        logical.append(item.operation, qargs, [])
    return logical


def _bound_logical_circuit(
    model: dict[str, Any],
    angles: np.ndarray,
    row_index: int,
    class_id: int,
    basis: str,
) -> QuantumCircuit:
    n_qubits = model["n_qubits"]
    circuit, x_params, theta_params = build_reupload_circuit(n_qubits)
    state = model["state"]
    bindings = {
        **{
            parameter: float(value)
            for parameter, value in zip(x_params, angles)
        },
        **{
            parameter: float(value)
            for parameter, value in zip(theta_params, state["theta"])
        },
    }
    bound = circuit.assign_parameters(bindings, inplace=False)
    if basis == "X":
        for q in range(n_qubits):
            bound.h(q)
    elif basis == "Y":
        for q in range(n_qubits):
            bound.sdg(q)
            bound.h(q)
    elif basis != "Z":
        raise ValueError(f"Unknown readout basis: {basis}")
    if bound.num_parameters:
        raise RuntimeError("Frozen circuit still has free parameters")
    model_id = model["model_id"]
    bound.name = (
        f"{model_id}_s42_val_c{class_id:02d}_row{row_index:03d}_{basis}"
    )
    bound.metadata = {
        "model_id": model_id,
        "seed": 42,
        "validation_row": int(row_index),
        "class_id": int(class_id),
        "basis": basis,
        "shots": SHOTS,
        "checkpoint_sha256": model["state_sha256"],
    }
    return bound


def _verify_and_save_isa(
    backend: Any,
    model: dict[str, Any],
    logical: QuantumCircuit,
    selected_layout: list[int],
    pub_index: int,
    output_dir: Path,
    output_root: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    n_qubits = model["n_qubits"]
    if logical.num_parameters != 0:
        raise RuntimeError(f"{logical.name} contains unbound parameters")
    if logical.num_clbits:
        raise RuntimeError("Logical unitary must not contain classical bits")
    path = output_dir / f"{logical.name}.qpy"
    existing_qpy = path.exists()
    if existing_qpy:
        if not path.is_file():
            raise RuntimeError(f"{logical.name} QPY path is not a file")
        with path.open("rb") as stream:
            restored = qpy.load(stream)
        if (
            len(restored) != 1
            or restored[0].name != logical.name
            or restored[0].num_parameters != 0
            or restored[0].metadata != logical.metadata
        ):
            raise RuntimeError(f"{logical.name} existing QPY metadata is invalid")
        measured = restored[0]
        compiled = measured.remove_final_measurements(inplace=False)
    else:
        compiled = transpile(
            logical,
            backend=backend,
            initial_layout=selected_layout,
            optimization_level=3,
            seed_transpiler=TRANSPILE_SEED,
            approximation_degree=1.0,
        )
        measured = _append_logical_measurements(compiled, n_qubits)
    if compiled.num_parameters != 0 or compiled.layout is None:
        raise RuntimeError(f"{logical.name} is not a bound ISA circuit")
    final_layout = [
        int(q) for q in compiled.layout.final_index_layout(filter_ancillas=True)
    ]
    if len(final_layout) != n_qubits:
        raise RuntimeError(f"{logical.name} final layout width mismatch")
    if final_layout != selected_layout:
        raise RuntimeError(
            f"{logical.name} did not preserve the selected physical layout"
        )
    logicalized = _logicalized(compiled, final_layout, n_qubits)
    if measured.num_clbits != n_qubits or tuple(
        register.name for register in measured.cregs
    ) != ("meas",):
        raise RuntimeError(f"{logical.name} has an unexpected measurement register")

    measure_map = []
    used_physical = set()
    for instruction in measured.data:
        qargs = tuple(measured.find_bit(q).index for q in instruction.qubits)
        if instruction.operation.name == "measure":
            physical = qargs[0]
            logical_q = final_layout.index(physical)
            classical = measured.find_bit(instruction.clbits[0]).index
            measure_map.append(
                {
                    "logical_qubit": logical_q,
                    "physical_qubit": physical,
                    "classical_bit": classical,
                }
            )
            used_physical.add(physical)
        if instruction.operation.name == "barrier":
            continue
        if not backend.target.instruction_supported(
            instruction.operation.name, qargs
        ):
            raise RuntimeError(
                f"{logical.name} has unsupported Target instruction "
                f"{instruction.operation.name}{qargs}"
            )
    measure_map.sort(key=lambda item: item["logical_qubit"])
    if (
        len(measure_map) != n_qubits
        or any(item["logical_qubit"] != item["classical_bit"] for item in measure_map)
        or used_physical != set(selected_layout)
    ):
        raise RuntimeError(f"{logical.name} measurement map is not q[i] -> c[i]")

    # shortcut: exact statevectors grow exponentially above 20 qubits; use a scalable equivalence checker if compiler behavior changes.
    exact_statevector_check = pub_index < len(READOUT_BASES) and n_qubits <= 20
    if exact_statevector_check:
        expected = Statevector.from_instruction(logical)
        actual = Statevector.from_instruction(logicalized)
        overlap = abs(np.vdot(expected.data, actual.data))
        if not math.isclose(overlap, 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise RuntimeError(
                f"{logical.name} logical/ISA statevector equivalence failed: {overlap}"
            )

    duration_estimator = getattr(measured, "estimate_duration", None)
    if not callable(duration_estimator):
        raise RuntimeError("Installed Qiskit cannot estimate Target circuit duration")
    duration = float(duration_estimator(backend.target))
    if not math.isfinite(duration) or duration < 0:
        raise RuntimeError(f"{logical.name} has invalid circuit duration")
    counts = {str(name): int(count) for name, count in measured.count_ops().items()}
    if measured.name != logical.name or measured.metadata != logical.metadata:
        raise RuntimeError(f"{logical.name} metadata changed during ISA compilation")

    if not existing_qpy:
        with path.open("xb") as stream:
            qpy.dump(measured, stream)
        with path.open("rb") as stream:
            restored = qpy.load(stream)
        if (
            len(restored) != 1
            or restored[0].name != logical.name
            or restored[0].num_parameters != 0
            or restored[0].metadata != logical.metadata
        ):
            raise RuntimeError(f"{logical.name} QPY round-trip failed")
    low_level = defaultdict(int)
    for instruction in measured.data:
        name = instruction.operation.name
        factor = {
            "rz": 1, "delay": 1, "sx": 2, "x": 2,
            "cx": 5, "cz": 5, "ecr": 5, "measure": 10,
            "reset": 17, "init": 50,
        }.get(name, 0)
        if factor:
            for qubit in instruction.qubits:
                physical = measured.find_bit(qubit).index
                low_level[physical] += factor
    return {
        **logical.metadata,
        "pub_index": pub_index,
        "qpy_file": str(path.relative_to(output_root)),
        "qpy_sha256": _sha256_file(path),
        "n_logical_qubits": n_qubits,
        "n_physical_circuit_qubits": int(measured.num_qubits),
        "n_classical_bits": int(measured.num_clbits),
        "logical_to_physical": final_layout,
        "measurement_map": measure_map,
        "operation_counts": counts,
        "depth": int(measured.depth()),
        "target_circuit_duration_seconds": duration,
        "exact_statevector_equivalence_checked": exact_statevector_check,
        "two_qubit_gate_count": sum(
            count
            for name, count in counts.items()
            if name in ("cz", "cx", "ecr")
        ),
        "low_level_instructions_by_physical_qubit_per_execution": {
            str(q): count for q, count in low_level.items()
        },
        "final_layout_preserved": final_layout == selected_layout,
    }


def _compile_models(
    backend: Any,
    models: list[dict[str, Any]],
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    selected_rows: list[int],
    layouts: dict[str, list[int]],
    output_root: Path = OUTPUT_DIR,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    entries_by_model: dict[str, list[dict[str, Any]]] = {}
    cost_by_model = {}
    for model in models:
        model_id = model["model_id"]
        n_qubits = model["n_qubits"]
        state = model["state"]
        _, angles = _transform(
            X_validation[selected_rows],
            state["pca_mean"],
            state["pca_components"],
            state["scaler_mean"],
            state["scaler_scale"],
        )
        if angles.shape != (N_EXAMPLES, n_qubits):
            raise RuntimeError(f"{model_id} input shape mismatch")
        layout = layouts[f"Q{n_qubits}"]
        circuit_dir = output_root / "circuits" / model_id
        if circuit_dir.exists():
            if not circuit_dir.is_dir():
                raise RuntimeError(f"{model_id} circuit path is not a directory")
        else:
            circuit_dir.mkdir(parents=True, exist_ok=False)
        logical_batch = []
        entry_list = []
        pub_index = 0
        for row_index, angle_row in zip(selected_rows, angles):
            class_id = int(y_validation[row_index])
            for basis in READOUT_BASES:
                logical_batch.append(
                    _bound_logical_circuit(
                        model, angle_row, row_index, class_id, basis
                    )
                )
                if len(logical_batch) == TRANSPILE_BATCH_SIZE:
                    compiled_entries = [
                        _verify_and_save_isa(
                            backend,
                            model,
                            circuit,
                            layout,
                            pub_index + offset,
                            circuit_dir,
                            output_root,
                        )
                        for offset, circuit in enumerate(logical_batch)
                    ]
                    entry_list.extend(compiled_entries)
                    pub_index += len(logical_batch)
                    logical_batch = []
        if logical_batch:
            entry_list.extend(
                _verify_and_save_isa(
                    backend,
                    model,
                    circuit,
                    layout,
                    pub_index + offset,
                    circuit_dir,
                    output_root,
                )
                for offset, circuit in enumerate(logical_batch)
            )
        if len(entry_list) != PUBS_PER_MODEL:
            raise RuntimeError(
                f"{model_id} compiled {len(entry_list)} PUBs; expected {PUBS_PER_MODEL}"
            )
        if len({item["qpy_file"] for item in entry_list}) != PUBS_PER_MODEL:
            raise RuntimeError(f"{model_id} QPY filenames are not unique")
        expected_files = {Path(item["qpy_file"]).name for item in entry_list}
        actual_files = {path.name for path in circuit_dir.iterdir() if path.is_file()}
        if actual_files != expected_files:
            raise RuntimeError(f"{model_id} circuit directory has unexpected QPY artifacts")
        duration_sum = sum(item["target_circuit_duration_seconds"] for item in entry_list)
        gate_counts = defaultdict(int)
        for item in entry_list:
            for name, count in item["operation_counts"].items():
                gate_counts[name] += count
        cost_by_model[model_id] = {
            "logical_qubits": n_qubits,
            "selected_layout": layout,
            "pubs": len(entry_list),
            "shots_per_pub": SHOTS,
            "executions": len(entry_list) * SHOTS,
            "target_gate_duration_seconds_per_shot_sum": duration_sum,
            "gate_time_seconds_for_shots": duration_sum * SHOTS,
            "aggregate_operation_counts_per_circuit_definition": dict(gate_counts),
        }
        entries_by_model[model_id] = entry_list
        print(
            f"{model_id}: compiled and verified {len(entry_list)} ISA/QPY PUBs; "
            f"target gate-time estimate={duration_sum * SHOTS:.3f}s",
            flush=True,
        )
    return entries_by_model, cost_by_model


def _check_job_limits(
    entries_by_model: dict[str, list[dict[str, Any]]],
    backend: Any,
) -> dict[str, Any]:
    low_level_cost = {
        "rz": 1, "delay": 1, "sx": 2, "x": 2,
        "cx": 5, "cz": 5, "ecr": 5, "measure": 10,
        "reset": 17, "init": 50,
    }
    result = {}
    for model_id, entries in entries_by_model.items():
        max_rz = max(item["operation_counts"].get("rz", 0) for item in entries)
        max_sx = max(item["operation_counts"].get("sx", 0) for item in entries)
        max_two_qubit = max(item["two_qubit_gate_count"] for item in entries)
        total_two_qubit = sum(item["two_qubit_gate_count"] for item in entries)
        low_level_per_qubit_per_execution: dict[int, int] = defaultdict(int)
        low_level_per_qubit_per_circuit: dict[int, int] = defaultdict(int)
        for item in entries:
            per_circuit = {
                int(q): int(count)
                for q, count in item[
                    "low_level_instructions_by_physical_qubit_per_execution"
                ].items()
            }
            for q, count in per_circuit.items():
                low_level_per_qubit_per_circuit[q] = max(
                    low_level_per_qubit_per_circuit[q], count
                )
                low_level_per_qubit_per_execution[q] += count * SHOTS
            # Include Runtime's default per-shot initialization conservatively.
            for measure in item["measurement_map"]:
                low_level_per_qubit_per_execution[measure["physical_qubit"]] += (
                    low_level_cost["init"] * SHOTS
                )
        max_low_level = max(low_level_per_qubit_per_execution.values(), default=0)
        max_low_level_per_circuit = max(
            low_level_per_qubit_per_circuit.values(), default=0
        )
        executions = len(entries) * SHOTS
        result[model_id] = {
            "pubs_per_job": len(entries),
            "executions_per_job": executions,
            "max_executions_per_job_limit": IBM_MAX_EXECUTIONS_PER_JOB,
            "max_rz_per_circuit": max_rz,
            "max_rz_limit": IBM_MAX_RZ_PER_CIRCUIT,
            "max_sx_per_circuit": max_sx,
            "max_sx_limit": IBM_MAX_SX_PER_CIRCUIT,
            "max_two_qubit_gates_per_circuit": max_two_qubit,
            "max_two_qubit_gates_limit": IBM_MAX_TWO_QUBIT_GATES_PER_CIRCUIT,
            "aggregate_two_qubit_gates_across_pub_circuits": total_two_qubit,
            "conservative_max_low_level_instructions_per_qubit": max_low_level,
            "max_low_level_instructions_per_qubit_per_circuit": (
                max_low_level_per_circuit
            ),
            "max_low_level_instructions_per_qubit_limit": (
                IBM_MAX_LOW_LEVEL_INSTRUCTIONS_PER_QUBIT
            ),
            "all_documented_limits_pass": bool(
                executions <= IBM_MAX_EXECUTIONS_PER_JOB
                and max_rz <= IBM_MAX_RZ_PER_CIRCUIT
                and max_sx <= IBM_MAX_SX_PER_CIRCUIT
                and max_two_qubit <= IBM_MAX_TWO_QUBIT_GATES_PER_CIRCUIT
                and max_low_level <= IBM_MAX_LOW_LEVEL_INSTRUCTIONS_PER_QUBIT
            ),
            "max_experiments_and_max_shots_used_as_limits": False,
        }
    result["official_limits_source"] = (
        "IBM Quantum Job limits docs, retrieved 2026-11-27; per job limits: "
        "10M executions, 26.8M low-level instructions per qubit, 30M RZ, "
        "20M SX, and 5M 2-qubit gates per circuit."
    )
    return result


def _cost_estimates(
    runtime: dict[str, Any],
    cost_by_model: dict[str, Any],
    entries_by_model: dict[str, list[dict[str, Any]]],
    backend: Any,
) -> dict[str, Any]:
    canary = runtime["canary"]
    canary_shots = canary["shots"]
    total_execs = TOTAL_SHOTS
    empirical_seconds = canary["job_usage_seconds"] * total_execs / canary_shots
    usage_estimation = canary.get("job_usage_estimation")
    estimate_seconds = (
        None
        if not isinstance(usage_estimation, dict)
        or usage_estimation.get("quantum_seconds") is None
        else float(usage_estimation["quantum_seconds"]) * total_execs / canary_shots
    )
    rep_delay = float(backend.default_rep_delay)
    reset_target = backend.target.get("reset")
    if reset_target is None:
        raise RuntimeError("Target has no reset duration for the official runtime estimate")
    per_model = {}
    for model_id, info in cost_by_model.items():
        entries = entries_by_model[model_id]
        reset_durations = [
            float(reset_target[(q,)].duration)
            for q in info["selected_layout"]
            if reset_target[(q,)] is not None
            and reset_target[(q,)].duration is not None
        ]
        if not reset_durations:
            raise RuntimeError(f"No reset duration available for {model_id}")
        reset_per_shot = max(reset_durations)
        gate_duration_shots = sum(
            item["target_circuit_duration_seconds"] * SHOTS for item in entries
        )
        executions = len(entries) * SHOTS
        rep_delay_seconds = rep_delay * executions
        reset_seconds = reset_per_shot * executions
        docs_estimate = 2.0 + gate_duration_shots + rep_delay_seconds + reset_seconds
        per_model[model_id] = {
            **info,
            "canary_actual_usage_scaled_seconds": (
                canary["job_usage_seconds"] * info["executions"] / canary_shots
            ),
            "canary_usage_estimation_scaled_seconds": (
                None
                if not isinstance(usage_estimation, dict)
                or usage_estimation.get("quantum_seconds") is None
                else float(usage_estimation["quantum_seconds"])
                * info["executions"] / canary_shots
            ),
            "B_target_gate_duration_seconds": gate_duration_shots,
            "C_rep_delay_seconds": rep_delay_seconds,
            "C_reset_init_seconds": reset_seconds,
            "C_overhead_seconds_assumed_per_job": 2.0,
            "C_documentation_runtime_estimate_seconds": docs_estimate,
            "C_assumed_internal_subjobs": 1,
        }
    availability = runtime["account_usage"]
    seconds_remaining = availability.get("usage_remaining_seconds")
    ru_remaining = availability.get("usage_remaining_ru")
    seconds_threshold = (
        None if seconds_remaining is None else 0.75 * float(seconds_remaining)
    )
    ru_threshold = None if ru_remaining is None else 0.75 * float(ru_remaining)
    seconds_estimates = [
        empirical_seconds,
        *[
            float(value["C_documentation_runtime_estimate_seconds"])
            for value in per_model.values()
        ],
    ]
    if estimate_seconds is not None:
        seconds_estimates.append(estimate_seconds)
    max_seconds_estimate = max(seconds_estimates)
    seconds_pass = (
        None
        if seconds_threshold is None
        else max_seconds_estimate <= seconds_threshold
    )
    return {
        "campaign": {
            "models": 3,
            "examples": N_EXAMPLES,
            "examples_per_class": EXAMPLES_PER_CLASS,
            "pubs_per_model": PUBS_PER_MODEL,
            "total_pubs": TOTAL_PUBS,
            "shots_per_pub": SHOTS,
            "shots_per_model": PUBS_PER_MODEL * SHOTS,
            "total_shots": TOTAL_SHOTS,
            "jobs_if_one_job_per_architecture": 3,
        },
        "A_canary_empirical": {
            "canary_actual_usage_seconds": canary["job_usage_seconds"],
            "canary_shots": canary_shots,
            "canary_usage_estimation": usage_estimation,
            "scaled_actual_usage_seconds_all_models": empirical_seconds,
            "scaled_usage_estimation_seconds_all_models": estimate_seconds,
            "scaled_actual_usage_seconds_per_model": {
                model_id: value["canary_actual_usage_scaled_seconds"]
                for model_id, value in per_model.items()
            },
            "scaled_usage_estimation_seconds_per_model": {
                model_id: value["canary_usage_estimation_scaled_seconds"]
                for model_id, value in per_model.items()
            },
            "limitation": (
                "Shot/PUB scaling from one Q8 canary; does not account for Q12/Q16 "
                "circuit duration differences or job-subjob variation."
            ),
        },
        "B_target_circuit_durations": {
            "per_model": {
                model_id: value["B_target_gate_duration_seconds"]
                for model_id, value in per_model.items()
            },
            "all_models_seconds": sum(
                value["B_target_gate_duration_seconds"] for value in per_model.values()
            ),
            "method": "sum of compiled circuit estimate_duration(Target) × 128 shots",
            "excludes": ["rep_delay", "reset/init", "Runtime overhead"],
        },
        "C_ibm_documentation_estimate": {
            "per_model": {
                model_id: value["C_documentation_runtime_estimate_seconds"]
                for model_id, value in per_model.items()
            },
            "all_models_seconds": sum(
                value["C_documentation_runtime_estimate_seconds"]
                for value in per_model.values()
            ),
            "per_model_components": {
                model_id: {
                    key: value[key]
                    for key in (
                        "C_rep_delay_seconds",
                        "C_reset_init_seconds",
                        "C_overhead_seconds_assumed_per_job",
                        "C_documentation_runtime_estimate_seconds",
                        "C_assumed_internal_subjobs",
                    )
                }
                for model_id, value in per_model.items()
            },
            "rep_delay_seconds": rep_delay,
            "formula": (
                "2s per assumed sub-job + (compiled circuit duration + "
                "backend.default_rep_delay + conservative parallel reset/init) "
                "× shots; 1 sub-job assumed per architecture job."
            ),
            "source": "IBM Quantum Runtime estimate-job-run-time documentation",
            "limitation": (
                "Approximation; Runtime can internally split a job, and actual "
                "queue, control-system and calibration overhead varies."
            ),
        },
        "account_limits_and_margin": {
            "usage_remaining_seconds": seconds_remaining,
            "usage_remaining_ru": ru_remaining,
            "required_reserved_fraction": 0.25,
            "maximum_planned_seconds_at_75_percent_rule": seconds_threshold,
            "maximum_planned_ru_at_75_percent_rule": ru_threshold,
            "max_seconds_estimate_considered": max_seconds_estimate,
            "seconds_estimates_fit_with_25_percent_reserve": seconds_pass,
            "estimated_resource_units": None,
            "resource_units_fit_with_25_percent_reserve": None,
            "ru_viability": (
                "NOT_CERTIFIABLE: no per-job RU data in canary metrics and "
                "job.usage(resource_units=True) is unsupported by installed runtime."
            ),
            "overall_viability_certified": False,
            "decision": "STOP_BEFORE_SUBMISSION",
        },
        "per_model": per_model,
    }


def _write_campaign_outputs(
    selected_rows: list[int],
    y_validation: np.ndarray,
    models: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    model_stats: dict[str, Any],
    calibration: dict[str, Any],
    runtime: dict[str, Any],
    layout: dict[str, Any],
    entries_by_model: dict[str, list[dict[str, Any]]],
    costs: dict[str, Any],
    job_limits: dict[str, Any],
    dataset_manifest: dict[str, Any],
    screening_integrity: dict[str, Any],
) -> None:
    _write_json(OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_CALIBRATION.json", calibration)
    _write_csv(
        OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_PREDICTIONS.csv",
        prediction_rows,
        [
            "model_id", "example_id", "validation_row", "true_label",
            "aer_predicted_label", "aer_correct", "aer_true_label_probability",
            "physical_status",
            *[f"aer_probability_class_{c:02d}" for c in range(N_CLASSES)],
        ],
    )
    calibration_hash = _sha256_file(
        OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_CALIBRATION.json"
    )
    circuit_manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": BACKEND_NAME,
        "instance": INSTANCE_NAME,
        "calibration_snapshot_sha256": calibration_hash,
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_manifest_sha256": _sha256_file(
            DATASET_DIR / "dataset_manifest.json"
        ),
        "validation_selection": {
            "seed": SELECTION_SEED,
            "rows": selected_rows,
            "examples": N_EXAMPLES,
            "examples_per_class": EXAMPLES_PER_CLASS,
            "class_counts": np.bincount(
                y_validation[selected_rows], minlength=N_CLASSES
            ).astype(int).tolist(),
            "selected_row_order": "ascending validation row index",
            "selected_before_physical_results": True,
        },
        "models": [
            {
                "model_id": model["model_id"],
                "checkpoint_id": model["checkpoint_id"],
                "n_qubits": model["n_qubits"],
                "steps": model["steps"],
                "seed": 42,
                "checkpoint_sha256": model["state_sha256"],
                "component_sha256": model["component_sha256"],
                "physical_layout": layout["layouts"][f"Q{model['n_qubits']}"],
                "nested_layouts": layout["nested"],
                "feature_order_per_basis": [
                    f"single-qubit expectations q0..q{model['n_qubits'] - 1}",
                    "adjacent-pair expectations "
                    + ", ".join(
                        f"(q{i},q{i + 1})" for i in range(model["n_qubits"] - 1)
                    ),
                ],
                "features_per_basis": 2 * model["n_qubits"] - 1,
                "total_features": 6 * model["n_qubits"] - 3,
                "aer_subset_reference": model_stats[model["model_id"]],
                "pubs": entries_by_model[model["model_id"]],
            }
            for model in models
        ],
        "campaign_totals": costs["campaign"],
        "submission": {
            "sampler_initialized": False,
            "sampler_run_called": False,
            "jobs_submitted": False,
            "explicit_execution_authorization_received": False,
        },
    }
    _write_json(
        OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_CIRCUIT_MANIFEST.json",
        circuit_manifest,
    )
    _write_json(
        OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_STATISTICS.json",
        {
            "status": "PHYSICAL_MEASUREMENTS_NOT_RUN",
            "primary_metric": "balanced_accuracy",
            "physical_results": None,
            "aer_mps_reference_on_selected_subset": model_stats,
            "planned_analysis_after_explicit_submission_authorization": {
                "metrics": [
                    "accuracy", "balanced_accuracy", "macro_precision",
                    "macro_recall", "macro_f1", "confusion_matrix",
                    "true_class_probability", "prediction_distribution",
                ],
                "paired_comparisons": ["Q12 vs Q8", "Q16 vs Q12"],
                "bootstrap": "class-stratified paired bootstrap; multiplicity adjusted",
                "permutation": "label permutation with multiplicity adjustment",
                "shots_uncertainty": (
                    "resample 128 bitstrings jointly within each PUB, reconstruct "
                    "all features from the same resampled bitstrings, then apply "
                    "the frozen readout"
                ),
                "aer_physical_comparison": "same selected 260 examples per model",
            },
            "interpretation": (
                "V2 VALIDATION has prior exploratory use. Future physical findings "
                "must be reported as exploratory, not confirmatory."
            ),
        },
    )
    _write_json(
        OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_PREFLIGHT.json",
        {
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "runtime": runtime,
            "calibration_snapshot_sha256": calibration_hash,
            "layout_selection": layout,
            "cost_estimates": costs,
            "documented_job_limits": job_limits,
            "campaigns": {
                model_id: {
                    "pubs": info["pubs"],
                    "shots_per_pub": SHOTS,
                    "shots": info["executions"],
                    "layout": info["selected_layout"],
                    "execution_limit_pass": job_limits[model_id][
                        "all_documented_limits_pass"
                    ],
                    "A_canary_actual_usage_seconds": info[
                        "canary_actual_usage_scaled_seconds"
                    ],
                    "A_canary_estimated_usage_seconds": info[
                        "canary_usage_estimation_scaled_seconds"
                    ],
                    "B_target_gate_duration_seconds": info[
                        "B_target_gate_duration_seconds"
                    ],
                    "C_runtime_documentation_estimate_seconds": info[
                        "C_documentation_runtime_estimate_seconds"
                    ],
                }
                for model_id, info in costs["per_model"].items()
            },
            "overall_decision": "STOP_BEFORE_SUBMISSION_RU_ESTIMATE_UNAVAILABLE",
            "test_accessed": False,
            "sampler_initialized": False,
            "sampler_run_called": False,
            "jobs_submitted": False,
        },
    )

    preflight = json.loads(
        (OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_PREFLIGHT.json").read_text(
            encoding="utf-8"
        )
    )
    limits = job_limits
    confidence = costs["account_limits_and_margin"]
    report_lines = [
        "# QNIM physical scaling preflight — IBM Marrakesh",
        "",
        "**STOP: prepared locally, no Sampler initialized and no IBM jobs submitted.**",
        "",
        "## Frozen models and fixed cohort",
        "",
        "- Models: Q8-50, Q12-50, Q16-50; seed 42. Checkpoint, theta, PCA, scaler, and readout array hashes were verified.",
        f"- V2 VALIDATION: {N_EXAMPLES} examples, exactly {EXAMPLES_PER_CLASS} per class, selected deterministically with seed {SELECTION_SEED}; identical rows across all architectures.",
        f"- Planned PUBs: {PUBS_PER_MODEL} per model, {TOTAL_PUBS} total; {SHOTS} shots/PUB; {TOTAL_SHOTS:,} shots total.",
        "- Aer/MPS reference accuracies on the full validation set were 8.00%, 11.69%, and 12.62% respectively; these are exploratory simulator results.",
        "",
        "## Current backend, calibration, jobs, and quota",
        "",
        f"- Backend: {runtime['backend']['name']}, operational={runtime['backend']['operational']}, pending jobs={runtime['backend']['pending_jobs_reported_by_backend']} (service query: {runtime['backend']['pending_jobs_returned_by_service']}).",
        f"- Calibration snapshot: {calibration['backend']['calibration_last_update']}; exact Target and calibration values are in `QNIM_PHYSICAL_SCALING_CALIBRATION.json`.",
        f"- Account remaining at query: {runtime['account_usage'].get('usage_remaining_seconds')} seconds; {runtime['account_usage'].get('usage_remaining_ru')} RU.",
        f"- 25% reserve gate: planned consumption must be at most {confidence['maximum_planned_seconds_at_75_percent_rule']} seconds and {confidence['maximum_planned_ru_at_75_percent_rule']} RU.",
        f"- q109: {next(p for p in calibration['qubit_calibrations'] if p['qubit'] == 109)['parameters']}; q118: {next(p for p in calibration['qubit_calibrations'] if p['qubit'] == 118)['parameters']}.",
        f"- Canary {CANARY_JOB_ID}: {runtime['canary']['status']}, {runtime['canary']['pubs']} circuits/PUBs, {runtime['canary']['shots']} shots, realized usage {runtime['canary']['job_usage_seconds']} s; `usage_estimation`={runtime['canary']['job_usage_estimation']}.",
        f"- `job.usage(resource_units=True)` supported: {runtime['runtime_api']['job_usage_resource_units_keyword_supported']}; no per-job RU value was returned by `job.metrics()`.",
        "",
        "## Layouts",
        "",
        f"- Nested connected path selected by one calibration-weighted search: {layout['selected_16_qubit_path']}.",
        f"- Q8 prefix: {layout['layouts']['Q8']}; Q12 prefix: {layout['layouts']['Q12']}; Q16: {layout['layouts']['Q16']}.",
        "- Ranking considers readout/SX/CZ errors, Target durations, T1, and T2; it is a ranking proxy, not a fidelity prediction. Exact final layouts are checked and stored per QPY.",
        f"- q109/q118 are {'included' if 109 in layout['selected_16_qubit_path'] or 118 in layout['selected_16_qubit_path'] else 'excluded'} from the selected 16-qubit path; calibration values and dates are preserved in the snapshot.",
        "",
        "## Three independent duration estimates",
        "",
        "| Model | PUBs | Shots | A: canary actual scaled (s) | A: canary usage estimate scaled (s) | B: Target gate time (s) | C: IBM docs estimate (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id, info in costs["per_model"].items():
        report_lines.append(
            f"| {model_id} | {info['pubs']} | {info['executions']} | "
            f"{info['canary_actual_usage_scaled_seconds']:.2f} | "
            f"{info['canary_usage_estimation_scaled_seconds']:.2f} | "
            f"{info['B_target_gate_duration_seconds']:.2f} | "
            f"{info['C_documentation_runtime_estimate_seconds']:.2f} |"
        )
    report_lines += [
        "",
        f"- Campaign total A (actual canary scaling): {costs['A_canary_empirical']['scaled_actual_usage_seconds_all_models']:.2f}s.",
        f"- Campaign total A (canary `usage_estimation` scaling): {costs['A_canary_empirical']['scaled_usage_estimation_seconds_all_models']:.2f}s.",
        f"- Campaign total B (compiled Target circuit durations): {costs['B_target_circuit_durations']['all_models_seconds']:.2f}s.",
        f"- Campaign total C (IBM documentation formula including rep_delay, conservative reset/init, and 2s/job): {costs['C_ibm_documentation_estimate']['all_models_seconds']:.2f}s.",
        "",
        "## Current per-job limit checks",
        "",
        f"- Proposed job count: 3 (one condition-pure job per architecture), 780 circuits/PUBs per job. IBM's current documented limit is based on 10 million executions per job; the separate PUB cap is not specified in that documentation.",
        f"- All compiled ISA checks pass: {all(item['all_documented_limits_pass'] for key, item in limits.items() if key != 'official_limits_source')}. Per-model checks are in `QNIM_PHYSICAL_SCALING_PREFLIGHT.json`.",
        "- No deprecated `backend.configuration().max_experiments` or `max_shots` values were used as authoritative limits.",
        "",
        "## Decision",
        "",
        f"- Seconds: the largest available estimate is {confidence['max_seconds_estimate_considered']:.2f}s against a 75%-of-remaining gate of {confidence['maximum_planned_seconds_at_75_percent_rule']:.2f}s; seconds gate={'PASS' if confidence['seconds_estimates_fit_with_25_percent_reserve'] else 'FAIL'}.",
        "- RU: BLOCKED. The canary exposes no per-job RU; the installed Runtime 0.46.1 does not accept `resource_units=True` on `job.usage()`, and no defensible RU estimate can be derived from the account-period aggregate.",
        "- Overall viability is not certified against both resource limits. **Do not submit any of the three jobs.** Refresh quota and obtain per-job RU estimation or an IBM-provided campaign estimate before seeking execution authorization. No partial campaign is recommended.",
        "",
        "## Prepared artifacts",
        "",
        "- `QNIM_PHYSICAL_SCALING_CIRCUIT_MANIFEST.json` and `circuits/`: 2,340 bound ISA circuits/QPY files with model/example/class/base, layout, measurement map, gate counts, duration, and SHA-256.",
        "- `QNIM_PHYSICAL_SCALING_PREDICTIONS.csv`: fixed-subset Aer/MPS reference predictions; physical fields explicitly marked `NOT_SUBMITTED`.",
        "- `QNIM_PHYSICAL_SCALING_STATISTICS.json`: Aer subset references and the prespecified physical analysis plan.",
        "- `QNIM_PHYSICAL_SCALING_CALIBRATION.json`: new sanitized calibration/Target snapshot.",
        "- `QNIM_PHYSICAL_SCALING_INTEGRITY.json`: hashes for models, data, circuit QPY, and generated artifacts.",
        "",
        "## Method/documentation references",
        "",
        "- [IBM Quantum job limits](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/job-limits): 10M executions/job, low-level instruction and gate limits; deprecated `max_experiments`/`max_shots` are explicitly not enforced.",
        "- [IBM Runtime usage estimates](https://quantum.cloud.ibm.com/docs/en/guides/estimate-job-run-time): approximately 2s per sub-job plus circuit duration and `rep_delay` per execution; local estimate is approximate.",
        "- [RuntimeJobV2 API](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/runtime-job-v2): usage and `usage_estimation` metadata.",
        "",
    ]
    with (OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_REPORT.md").open(
        "x", encoding="utf-8"
    ) as stream:
        stream.write("\n".join(report_lines))
    del preflight


def prepare_campaigns() -> Path:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_DIR}")
    X_validation, y_validation, models, dataset_manifest, screening_integrity = (
        _load_dataset_and_models()
    )
    selected_rows = _select_validation_rows(y_validation)

    service = _connect_runtime()
    backend = service.backend(BACKEND_NAME)
    runtime = _runtime_preflight(service, backend)
    if not runtime["backend"]["operational"]:
        raise RuntimeError("ibm_marrakesh is not operational")
    calibration = _current_target_snapshot(backend)
    calibration["instance"] = INSTANCE_NAME
    calibration["jobs_submitted"] = False

    qubit_calibrations, cz_calibrations = _calibration_maps(backend)
    layout = _choose_nested_layout(backend, qubit_calibrations, cz_calibrations)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    (OUTPUT_DIR / "circuits").mkdir()
    selected_examples, prediction_rows, model_stats = _select_examples(
        X_validation, y_validation, models
    )
    if selected_examples != selected_rows:
        raise RuntimeError("Validation selection changed between preflight phases")
    entries_by_model, cost_by_model = _compile_models(
        backend, models, X_validation, y_validation, selected_rows, layout["layouts"]
    )
    job_limits = _check_job_limits(entries_by_model, backend)
    runtime_final_usage = service.usage()
    final_usage = {
        key: runtime_final_usage.get(key)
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
    final_usage["usage_remaining_ru"] = (
        None
        if runtime_final_usage.get("usage_limit_ru") is None
        or runtime_final_usage.get("usage_consumed_ru") is None
        else float(runtime_final_usage["usage_limit_ru"])
        - float(runtime_final_usage["usage_consumed_ru"])
    )
    runtime["account_usage_at_start"] = runtime["account_usage"]
    runtime["account_usage"] = final_usage
    runtime["account_usage_captured_at_utc"] = datetime.now(timezone.utc).isoformat()
    costs = _cost_estimates(runtime, cost_by_model, entries_by_model, backend)

    _write_campaign_outputs(
        selected_rows,
        y_validation,
        models,
        prediction_rows,
        model_stats,
        calibration,
        runtime,
        layout,
        entries_by_model,
        costs,
        job_limits,
        dataset_manifest,
        screening_integrity,
    )
    files = [
        path for path in OUTPUT_DIR.rglob("*")
        if path.is_file() and path.name != "QNIM_PHYSICAL_SCALING_INTEGRITY.json"
    ]
    integrity = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_directory": str(OUTPUT_DIR.relative_to(ROOT)),
        "dataset_manifest_sha256": _sha256_file(
            DATASET_DIR / "dataset_manifest.json"
        ),
        "dataset_input_sha256": {
            name: dataset_manifest["file_sha256"][name]
            for name in ("X_val_raw.npy", "y_val.npy")
        },
        "screening_integrity_sha256": _sha256_file(
            SCREENING_DIR / "QNIM_FAST_SCALING_INTEGRITY.json"
        ),
        "model_checkpoint_sha256": {
            model["model_id"]: model["state_sha256"] for model in models
        },
        "model_component_sha256": {
            model["model_id"]: model["component_sha256"] for model in models
        },
        "calibration_snapshot_sha256": _sha256_file(
            OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_CALIBRATION.json"
        ),
        "circuit_count": sum(len(rows) for rows in entries_by_model.values()),
        "qpy_sha256": {
            item["qpy_file"]: item["qpy_sha256"]
            for rows in entries_by_model.values()
            for item in rows
        },
        "artifact_sha256": {
            str(path.relative_to(OUTPUT_DIR)): _sha256_file(path)
            for path in files
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "qiskit": qiskit.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
        },
        "test_accessed": False,
        "sampler_initialized": False,
        "sampler_run_called": False,
        "jobs_submitted": False,
        "explicit_execution_authorization_received": False,
    }
    _write_json(OUTPUT_DIR / "QNIM_PHYSICAL_SCALING_INTEGRITY.json", integrity)
    print(f"Preflight complete; no jobs submitted: {OUTPUT_DIR}", flush=True)
    for model_id, info in costs["per_model"].items():
        print(
            f"{model_id}: {info['pubs']} PUBs, {info['executions']} shots, "
            f"A={info['canary_actual_usage_scaled_seconds']:.2f}s, "
            f"B={info['B_target_gate_duration_seconds']:.2f}s, "
            f"C={info['C_documentation_runtime_estimate_seconds']:.2f}s",
            flush=True,
        )
    return OUTPUT_DIR


if __name__ == "__main__":
    prepare_campaigns()
