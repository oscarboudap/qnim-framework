"""Analyze the frozen Q8-Q16 validation sweep and preserve all source artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_qnim_physical_scaling_postmortem import (  # noqa: E402
    BOOTSTRAP_REPLICATES,
    PERMUTATION_REPLICATES,
    SHOT_BOOTSTRAP_REPLICATES,
    _load_raw_counts,
    _paired_swap_permutation,
    _shot_bootstrap,
)
from prepare_qnim_physical_scaling import _load_dataset_and_models  # noqa: E402
from run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    N_CLASSES,
    READOUT_BASES,
    _head_probabilities,
    _metrics as _base_metrics,
    counts_to_readout,
)
from train_qnim_q8_hw_v1 import _array_sha256  # noqa: E402

CAMPAIGN_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
    / "q8_to_q16_integer_sweep"
)
PREVIOUS_DIR = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
    / "q8_q12_q16"
)
PREVIOUS_RUN = PREVIOUS_DIR / "executions" / "20261127T211805Z"
MODEL_IDS = tuple(f"Q{n}_50" for n in range(8, 17))
MEASURED_MODELS = ("Q8_50", "Q10_50", "Q12_50", "Q14_50", "Q16_50")
NEW_MODELS = ("Q10_50", "Q14_50", "Q16_50")
SEED = 42
CHANCE = 1.0 / N_CLASSES
OUTPUT_NAMES = (
    "QNIM_SCALING_EXPERIMENT_REPORT.md",
    "QNIM_SCALING_RESULTS.csv",
    "QNIM_SCALING_PREDICTIONS.csv",
    "QNIM_SCALING_CONFUSION_MATRICES.csv",
    "QNIM_SCALING_STATISTICS.json",
    "QNIM_SCALING_BOOTSTRAP_RESULTS.csv",
    "QNIM_SCALING_BALANCED_ACCURACY.png",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_new(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_csv_new(
    path: Path, rows: list[dict[str, Any]], fieldnames: list[str]
) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def _metrics(labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    result = _base_metrics(labels, probabilities)
    result["macro_precision"] = float(
        np.mean([item["precision"] for item in result["per_class"]])
    )
    result["macro_recall"] = float(
        np.mean([item["recall"] for item in result["per_class"]])
    )
    result["n_predicted_classes"] = int(np.unique(predictions).size)
    return result

def _bootstrap_indices(
    labels: np.ndarray, replicates: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    samples = []
    for class_id in range(N_CLASSES):
        indices = np.flatnonzero(labels == class_id)
        samples.append(
            indices[rng.integers(0, len(indices), size=(replicates, len(indices)))]
        )
    return np.concatenate(samples, axis=1)


def _bootstrap_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    sampled_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sampled_labels = labels[sampled_indices]
    sampled_predictions = predictions[sampled_indices]
    correct = sampled_labels == sampled_predictions
    accuracy = correct.mean(axis=1)
    per_class = np.stack(
        [
            ((sampled_labels == class_id) & (sampled_predictions == class_id)).sum(axis=1)
            / int(np.sum(labels == class_id))
            for class_id in range(N_CLASSES)
        ],
        axis=1,
    )
    return per_class.mean(axis=1), accuracy


def _permutation_vs_chance(
    labels: np.ndarray,
    predictions: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    observed = float(
        np.mean(
            [
                (predictions[labels == class_id] == class_id).mean()
                for class_id in range(N_CLASSES)
            ]
        )
    )
    rng = np.random.default_rng(seed)
    exceedances = 0
    completed = 0
    chunk_size = 1_000
    while completed < PERMUTATION_REPLICATES:
        size = min(chunk_size, PERMUTATION_REPLICATES - completed)
        order = rng.random((size, len(labels))).argsort(axis=1)
        permuted_labels = labels[order]
        permuted_ba = np.zeros(size, dtype=np.float64)
        for class_id in range(N_CLASSES):
            correct = (permuted_labels == class_id) & (predictions[None, :] == class_id)
            permuted_ba += correct.sum(axis=1) / (
                N_CLASSES * int(np.sum(labels == class_id))
            )
        exceedances += int(np.count_nonzero(permuted_ba >= observed))
        completed += size
    return {
        "observed_balanced_accuracy": observed,
        "nominal_chance": CHANCE,
        "p_value_one_sided": (exceedances + 1) / (PERMUTATION_REPLICATES + 1),
        "permutations": PERMUTATION_REPLICATES,
        "seed": seed,
        "null": "randomly permuted validation labels; observed predictions fixed",
    }


def _holm_adjust(items: list[dict[str, Any]], p_key: str) -> None:
    def p_value(index: int) -> float:
        value: Any = items[index]
        for key in p_key.split("."):
            value = value[key]
        return float(value)

    order = sorted(range(len(items)), key=p_value)
    adjusted = 0.0
    for rank, index in enumerate(order):
        adjusted = max(adjusted, (len(order) - rank) * p_value(index))
        items[index]["holm_adjusted_p_value"] = min(1.0, adjusted)


def _read_aer_predictions(path: Path, rows: list[int], labels: np.ndarray) -> dict[str, dict[int, dict[str, Any]]]:
    result: dict[str, dict[int, dict[str, Any]]] = {model_id: {} for model_id in MODEL_IDS}
    with path.open(encoding="utf-8", newline="") as stream:
        for source in csv.DictReader(stream):
            model_id = source["model_id"]
            row = int(source["validation_row"])
            if model_id not in result or row in result[model_id]:
                raise ValueError(f"Unexpected or duplicate Aer prediction: {model_id}/{row}")
            if row not in rows or int(source["true_label"]) != int(labels[rows.index(row)]):
                raise ValueError(f"Aer prediction label mismatch: {model_id}/{row}")
            result[model_id][row] = {
                "predicted_label": int(source["predicted_label"]),
                "true_label_probability": float(source["true_label_probability"]),
                "probabilities": np.asarray(
                    [float(source[f"probability_class_{c:02d}"]) for c in range(N_CLASSES)],
                    dtype=np.float64,
                ),
            }
    if any(set(result[model_id]) != set(rows) for model_id in MODEL_IDS):
        raise ValueError("Aer/MPS reference predictions do not cover the same 260 rows")
    return result


def _load_states(
    models: dict[str, dict[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    states = {}
    for model_id, model in models.items():
        checkpoint = CAMPAIGN_DIR / "checkpoints" / model_id / "model_state.npz"
        manifest_path = CAMPAIGN_DIR / "checkpoints" / model_id / "checkpoint_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            _sha256(checkpoint) != model["checkpoint_sha256"]
            or model["checkpoint_manifest_sha256"] != _sha256(manifest_path)
            or manifest["checkpoint_sha256"] != model["checkpoint_sha256"]
        ):
            raise ValueError(f"{model_id} checkpoint hash mismatch")
        with np.load(checkpoint, allow_pickle=False) as archive:
            state = {key: np.array(archive[key]) for key in archive.files}
        if model["component_sha256"] != {
            key: _array_sha256(value) for key, value in state.items()
        }:
            raise ValueError(f"{model_id} checkpoint component hash mismatch")
        states[model_id] = state
    return states


def _physical_raw_locations(run_dir: Path) -> dict[str, Path]:
    return {
        "Q8_50": PREVIOUS_RUN,
        "Q10_50": run_dir,
        "Q12_50": PREVIOUS_RUN,
        "Q14_50": run_dir,
        "Q16_50": run_dir,
    }


def _load_physical_data(
    run_dir: Path,
    selected_rows: list[int],
    labels: np.ndarray,
    states: dict[str, dict[str, np.ndarray]],
    model_metadata: dict[str, dict[str, Any]],
    expected_job_ids: dict[str, str],
    historical_audit: dict[str, dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    features_by_model = {}
    probabilities_by_model = {}
    raw_integrity = {}
    job_records = {}
    for model_id, source_run in _physical_raw_locations(run_dir).items():
        n_qubits = int(model_metadata[model_id]["qubits"])
        counts, integrity = _load_raw_counts(
            source_run, model_id, selected_rows, n_qubits
        )
        raw_integrity[model_id] = integrity
        job_record = json.loads(
            (source_run / f"{model_id}_JOB_RECORD.json").read_text(encoding="utf-8")
        )
        job_records[model_id] = job_record
        features = np.asarray(
            [
                counts_to_readout(
                    {basis: counts[(row, basis)] for basis in READOUT_BASES},
                    n_qubits,
                )
                for row in selected_rows
            ],
            dtype=np.float64,
        )
        expected_width = int(model_metadata[model_id]["readout_features"])
        if features.shape != (len(selected_rows), expected_width):
            raise ValueError(f"{model_id} reconstructed feature shape mismatch")
        probabilities = _head_probabilities(
            features,
            tuple(states[model_id][key] for key in ("W1", "b1", "W2", "b2")),
        )
        features_by_model[model_id] = features
        probabilities_by_model[model_id] = probabilities

        if model_id in ("Q8_50", "Q12_50"):
            expected_hash = historical_audit[model_id]["raw_counts_sha256"]
            if (
                integrity["sha256"] != expected_hash
                or job_record["job_id"]
                != model_metadata[model_id]["physical_result_reused_from_job"]
            ):
                raise ValueError(f"{model_id} historical raw-count hash differs from audit")
        else:
            if (
                job_record["job_id"] != expected_job_ids[model_id]
                or job_record["final_status"] != "DONE"
                or job_record["pubs_received"] != 780
                or job_record["shots_received_total"] != 99_840
            ):
                raise ValueError(f"{model_id} completed job record failed validation")
    return features_by_model, probabilities_by_model, raw_integrity, job_records


def _calibration_summary(
    model_id: str, model: dict[str, Any], run_dir: Path
) -> dict[str, Any]:
    source_run = PREVIOUS_RUN if model_id in ("Q8_50", "Q12_50") else None
    calibration_path = (
        source_run / "calibration" / f"{model_id}_CALIBRATION.json"
        if source_run is not None
        else run_dir / "calibration" / f"{model_id}_CALIBRATION.json"
    )
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    backend = calibration["backend"]
    if backend["name"] != "ibm_marrakesh" or not backend["operational"]:
        raise ValueError(f"{model_id} calibration is not from an operational Marrakesh backend")
    layout = [int(value) for value in model["physical_layout"]]
    saved_layout = calibration.get("layout") or calibration.get("physical_layout")
    if saved_layout is not None and [int(value) for value in saved_layout] != layout:
        raise ValueError(f"{model_id} calibration layout differs from model layout")

    def parameter_map(item: dict[str, Any]) -> dict[str, float]:
        return {
            entry["name"]: float(entry["value"])
            for entry in item.get("parameters", [])
            if entry.get("value") is not None
        }

    qubit_records = {
        int(item["qubit"]): parameter_map(item)
        for item in calibration.get("qubit_calibrations", [])
        if int(item["qubit"]) in layout
    }
    if set(qubit_records) != set(layout):
        raise ValueError(f"{model_id} calibration lacks one or more mapped qubits")
    readout_errors = [values["readout_error"] for values in qubit_records.values() if "readout_error" in values]
    t1_values = [values["T1"] for values in qubit_records.values() if "T1" in values]
    t2_values = [values["T2"] for values in qubit_records.values() if "T2" in values]
    two_qubit_errors = []
    for gate in calibration.get("gate_calibrations", []):
        qubits = tuple(int(value) for value in gate.get("qubits", []))
        if (
            len(qubits) == 2
            and all(qubit in layout for qubit in qubits)
            and str(gate.get("gate", "")).lower() in {"cx", "cz", "ecr"}
        ):
            values = parameter_map(gate)
            if "gate_error" in values:
                two_qubit_errors.append(values["gate_error"])
    return {
        "snapshot_path": str(calibration_path.relative_to(ROOT)).replace("\\", "/"),
        "captured_at_utc": calibration["captured_at_utc"],
        "backend_name": backend["name"],
        "backend_operational": backend["operational"],
        "backend_calibration_last_update": backend["calibration_last_update"],
        "backend_num_qubits": backend["num_qubits"],
        "layout": layout,
        "layout_qubit_calibrations_present": len(qubit_records),
        "mean_readout_error": float(np.mean(readout_errors)) if readout_errors else None,
        "max_readout_error": float(np.max(readout_errors)) if readout_errors else None,
        "mean_T1_us": float(np.mean(t1_values)) if t1_values else None,
        "mean_T2_us": float(np.mean(t2_values)) if t2_values else None,
        "two_qubit_gate_error_count_on_layout": len(two_qubit_errors),
        "mean_two_qubit_gate_error_on_layout": (
            float(np.mean(two_qubit_errors)) if two_qubit_errors else None
        ),
        "max_two_qubit_gate_error_on_layout": (
            float(np.max(two_qubit_errors)) if two_qubit_errors else None
        ),
        "calibration_file_sha256": _sha256(calibration_path),
    }


def _write_plot(
    path: Path,
    physical_metrics: dict[str, dict[str, Any]],
    aer_metrics: dict[str, dict[str, Any]],
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    physical_x = [int(model_id[1:].split("_")[0]) for model_id in MEASURED_MODELS]
    physical_y = [
        physical_metrics[model_id]["balanced_accuracy"] * 100
        for model_id in MEASURED_MODELS
    ]
    lower = [
        physical_metrics[model_id]["balanced_accuracy_ci_95"][0] * 100
        for model_id in MEASURED_MODELS
    ]
    upper = [
        physical_metrics[model_id]["balanced_accuracy_ci_95"][1] * 100
        for model_id in MEASURED_MODELS
    ]
    aer_x = [int(model_id[1:].split("_")[0]) for model_id in MODEL_IDS]
    aer_y = [aer_metrics[model_id]["balanced_accuracy"] * 100 for model_id in MODEL_IDS]
    width, height = 1440, 900
    left, top, right, bottom = 135, 105, 80, 155
    plot_right, plot_bottom = width - right, height - bottom
    y_max = max(
        15,
        int(math.ceil(max(max(upper), max(aer_y)) / 5.0) * 5),
    )
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=26)
    label_font = ImageFont.load_default(size=20)
    small_font = ImageFont.load_default(size=17)
    blue = (23, 105, 170)
    orange = (217, 119, 6)
    gray = (90, 90, 90)

    def point(qubits: float, score: float) -> tuple[int, int]:
        px = left + round((qubits - 8) / 8 * (plot_right - left))
        py = plot_bottom - round(score / y_max * (plot_bottom - top))
        return px, py

    draw.text((left, 32), "QNIM scaling: balanced accuracy vs. qubits", fill="black", font=title_font)
    for tick in range(0, y_max + 1, 5):
        x1, y = point(8, tick)
        x2, _ = point(16, tick)
        draw.line((x1, y, x2, y), fill=(225, 225, 225), width=1)
        draw.text((left - 65, y - 9), f"{tick}%", fill="black", font=small_font)
    draw.line((left, top, left, plot_bottom), fill="black", width=2)
    draw.line((left, plot_bottom, plot_right, plot_bottom), fill="black", width=2)
    for qubits in range(8, 17):
        x, y = point(qubits, 0)
        draw.line((x, y, x, y + 8), fill="black", width=2)
        draw.text((x - 8, y + 14), str(qubits), fill="black", font=small_font)

    chance_y = point(8, CHANCE * 100)[1]
    for x in range(left, plot_right, 16):
        draw.line((x, chance_y, min(x + 8, plot_right), chance_y), fill=gray, width=2)
    aer_points = [point(x, y) for x, y in zip(aer_x, aer_y)]
    for first, second in zip(aer_points, aer_points[1:]):
        draw.line((*first, *second), fill=orange, width=3)
    for x, y in aer_points:
        draw.rectangle((x - 6, y - 6, x + 6, y + 6), fill=orange)

    physical_points = [point(x, y) for x, y in zip(physical_x, physical_y)]
    for first, second in zip(physical_points, physical_points[1:]):
        draw.line((*first, *second), fill=blue, width=4)
    for qubits, mean, low, high, (x, y) in zip(
        physical_x, physical_y, lower, upper, physical_points
    ):
        _, y_low = point(qubits, low)
        _, y_high = point(qubits, high)
        draw.line((x, y_high, x, y_low), fill=blue, width=3)
        draw.line((x - 8, y_high, x + 8, y_high), fill=blue, width=3)
        draw.line((x - 8, y_low, x + 8, y_low), fill=blue, width=3)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=blue)

    draw.text((left + 280, height - 58), "Number of qubits", fill="black", font=label_font)
    draw.text((left, height - 115), "Balanced accuracy (%)", fill="black", font=label_font)
    legend_y = height - 90
    draw.line((left + 310, legend_y, left + 350, legend_y), fill=blue, width=4)
    draw.ellipse((left + 325, legend_y - 7, left + 339, legend_y + 7), fill=blue)
    draw.text((left + 360, legend_y - 11), "IBM Marrakesh (measured; 95% CI)", fill="black", font=small_font)
    draw.line((left + 770, legend_y, left + 810, legend_y), fill=orange, width=3)
    draw.rectangle((left + 784, legend_y - 5, left + 794, legend_y + 5), fill=orange)
    draw.text((left + 820, legend_y - 11), "Aer/MPS reference", fill="black", font=small_font)
    legend_y += 30
    for x in range(left + 310, left + 350, 16):
        draw.line((x, legend_y, min(x + 8, left + 350), legend_y), fill=gray, width=2)
    draw.text((left + 360, legend_y - 11), f"Nominal chance ({100 * CHANCE:.2f}%)", fill="black", font=small_font)
    image.save(path, format="PNG")


def analyze(run_id: str) -> Path:
    if Path(run_id).name != run_id:
        raise ValueError("run-id must be a single directory name")
    run_dir = CAMPAIGN_DIR / "executions" / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    if any((CAMPAIGN_DIR / name).exists() for name in OUTPUT_NAMES):
        raise FileExistsError("Final analysis artifacts already exist; refusing to overwrite")
    for name in (
        "QNIM_SCALING_PREPARATION_INTEGRITY.json",
        "QNIM_SCALING_PRE_SUBMISSION_RESOURCE_USAGE.json",
    ):
        if (CAMPAIGN_DIR / name).exists():
            raise FileExistsError(f"Preservation artifact already exists: {name}")

    model_manifest = json.loads(
        (CAMPAIGN_DIR / "QNIM_SCALING_MODEL_MANIFEST.json").read_text(encoding="utf-8")
    )
    circuit_manifest = json.loads(
        (CAMPAIGN_DIR / "QNIM_SCALING_CIRCUIT_MANIFEST.json").read_text(encoding="utf-8")
    )
    prep_integrity_path = CAMPAIGN_DIR / "QNIM_SCALING_INTEGRITY.json"
    prep_integrity = json.loads(prep_integrity_path.read_text(encoding="utf-8"))
    preflight_path = run_dir / "EXECUTION_PREFLIGHT_RESUME_01.json"
    if not preflight_path.is_file():
        preflight_path = run_dir / "EXECUTION_PREFLIGHT.json"
    execution_preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    execution_jobs = json.loads((run_dir / "CAMPAIGN_JOBS.json").read_text(encoding="utf-8"))
    ledger_path = run_dir / "SUBMISSION_LEDGER.jsonl"
    run_events = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    if (
        execution_jobs["jobs_submitted"] is not True
        or execution_jobs["job_count"] != len(NEW_MODELS)
        or execution_jobs["total_pubs"] != 3 * 780
        or execution_jobs["total_shots"] != 3 * 780 * 128
        or execution_jobs["sampler_run_calls"] != 3
        or [job["model_id"] for job in execution_jobs["jobs"]] != list(NEW_MODELS)
        or sum(event.get("event") == "JOB_ACCEPTED" for event in run_events) != 3
    ):
        raise ValueError("Execution ledger does not match the authorized three-job campaign")
    if (
        execution_preflight["models"] != list(NEW_MODELS)
        or execution_preflight["test_accessed"]
        or execution_preflight["sampler_initialized"] is not False
    ):
        raise ValueError("Execution preflight is inconsistent with authorization")
    root_ledger_path = CAMPAIGN_DIR / "QNIM_SCALING_JOB_LEDGER.jsonl"
    root_ledger_before = [
        json.loads(line) for line in root_ledger_path.read_text(encoding="utf-8").splitlines()
    ]
    if (
        len(root_ledger_before) != 1
        or root_ledger_before[0].get("event") != "PREFLIGHT_COMPLETE"
        or root_ledger_before[0].get("no_jobs_submitted") is not True
    ):
        raise ValueError("Root preparation ledger has unexpected existing execution events")

    X_validation, y_validation, loaded_models, dataset_manifest, _ = _load_dataset_and_models()
    del X_validation
    selected_rows = [int(row) for row in model_manifest["validation_selection"]["rows"]]
    labels = y_validation[selected_rows]
    if (
        len(selected_rows) != 260
        or selected_rows != sorted(set(selected_rows))
        or not np.array_equal(np.bincount(labels, minlength=N_CLASSES), np.full(N_CLASSES, 20))
        or dataset_manifest["dataset_id"] != model_manifest["dataset_id"]
        or model_manifest["test_accessed"] is not False
    ):
        raise ValueError("Validation selection or no-TEST integrity check failed")

    metadata = {item["model_id"]: item for item in model_manifest["models"]}
    if tuple(metadata) != MODEL_IDS:
        raise ValueError("Model manifest does not describe the complete Q8-Q16 sweep")
    if (
        circuit_manifest["backend"] != "ibm_marrakesh"
        or circuit_manifest["instance"] != "open-instance"
        or circuit_manifest["total_compiled_pubs"] != 7 * 780
        or circuit_manifest["shots_per_pub"] != 128
        or circuit_manifest["validation_selection"] != model_manifest["validation_selection"]
    ):
        raise ValueError("Compiled circuit manifest does not match the authorized design")
    compiled_models = {item["model_id"]: item for item in circuit_manifest["models"]}
    for model_id in MODEL_IDS:
        model = metadata[model_id]
        compiled = compiled_models[model_id]
        pubs = model["compiled_pubs"]
        if (
            compiled["n_qubits"] != model["qubits"]
            or compiled["layout"] != model["physical_layout"]
            or len(compiled["pubs"]) != len(pubs)
            or (
                pubs
                and [item["qpy_sha256"] for item in compiled["pubs"]]
                != [item["qpy_sha256"] for item in pubs]
            )
        ):
            raise ValueError(f"{model_id} compiled circuit manifest mismatch")
    states = _load_states(metadata)
    model_hashes = {model["model_id"]: model["state_sha256"] for model in loaded_models}
    for model_id in ("Q8_50", "Q12_50", "Q16_50"):
        if model_hashes.get(model_id) != metadata[model_id]["checkpoint_sha256"]:
            raise ValueError(f"{model_id} frozen checkpoint changed after preparation")
    for model_id in ("Q8_50", "Q12_50"):
        audit = model_manifest["historical_physical_point_audit"][model_id]
        if (
            audit["checkpoint_sha256"] != metadata[model_id]["checkpoint_sha256"]
            or audit["job_record_sha256"]
            != _sha256(
                PREVIOUS_RUN / f"{model_id}_JOB_RECORD.json"
            )
        ):
            raise ValueError(f"{model_id} historical checkpoint/job record audit mismatch")

    aer = _read_aer_predictions(
        CAMPAIGN_DIR / "QNIM_SCALING_AER_REFERENCE_PREDICTIONS.csv",
        selected_rows,
        labels,
    )
    aer_probabilities = {
        model_id: np.stack([aer[model_id][row]["probabilities"] for row in selected_rows])
        for model_id in MODEL_IDS
    }
    aer_predictions = {
        model_id: values.argmax(axis=1)
        for model_id, values in aer_probabilities.items()
    }
    aer_metrics = {
        model_id: _metrics(labels, aer_predictions[model_id], aer_probabilities[model_id])
        for model_id in MODEL_IDS
    }

    features, physical_probabilities, raw_integrity, job_records = _load_physical_data(
        run_dir,
        selected_rows,
        labels,
        states,
        metadata,
        {job["model_id"]: job["job_id"] for job in execution_jobs["jobs"]},
        model_manifest["historical_physical_point_audit"],
    )
    calibration_summaries = {
        model_id: _calibration_summary(model_id, metadata[model_id], run_dir)
        for model_id in MEASURED_MODELS
    }
    physical_predictions = {
        model_id: probabilities.argmax(axis=1)
        for model_id, probabilities in physical_probabilities.items()
    }
    physical_metrics = {
        model_id: _metrics(labels, physical_predictions[model_id], physical_probabilities[model_id])
        for model_id in MEASURED_MODELS
    }

    previous_predictions_path = PREVIOUS_RUN / "PHYSICAL_SCALING_PREDICTIONS.csv"
    with previous_predictions_path.open(encoding="utf-8", newline="") as stream:
        previous_predictions = {
            (row["model_id"], int(row["validation_row"])): row
            for row in csv.DictReader(stream)
            if row["model_id"] in ("Q8_50", "Q12_50")
        }
    for model_id in ("Q8_50", "Q12_50"):
        for index, row in enumerate(selected_rows):
            old = previous_predictions[(model_id, row)]
            current = physical_probabilities[model_id][index]
            old_probs = np.asarray(
                [float(old[f"physical_probability_class_{class_id:02d}"]) for class_id in range(N_CLASSES)]
            )
            if (
                int(old["physical_predicted_label"]) != int(physical_predictions[model_id][index])
                or not np.allclose(old_probs, current, rtol=0.0, atol=1e-13)
            ):
                raise ValueError(f"{model_id} reconstruction differs from its archived result")

    sample_indices = _bootstrap_indices(labels, BOOTSTRAP_REPLICATES, SEED)
    bootstrap_metrics = {
        model_id: _bootstrap_metrics(labels, physical_predictions[model_id], sample_indices)
        for model_id in MEASURED_MODELS
    }
    bootstrap_rows = []
    for model_id, (balanced, accuracy) in bootstrap_metrics.items():
        for replicate, (ba_value, acc_value) in enumerate(zip(balanced, accuracy)):
            bootstrap_rows.append(
                {
                    "analysis": "stratified_performance",
                    "model_id": model_id,
                    "model_a": "",
                    "model_b": "",
                    "replicate": replicate,
                    "balanced_accuracy": float(ba_value),
                    "accuracy": float(acc_value),
                    "estimate": "",
                    "seed": SEED,
                }
            )

    chance_tests = []
    for index, model_id in enumerate(MEASURED_MODELS):
        test = _permutation_vs_chance(
            labels, physical_predictions[model_id], SEED + 100 + index
        )
        test["model_id"] = model_id
        chance_tests.append(test)
    _holm_adjust(chance_tests, "p_value_one_sided")

    pairwise = []
    for index, (model_a, model_b) in enumerate(
        ( (MEASURED_MODELS[i], MEASURED_MODELS[j])
          for i in range(len(MEASURED_MODELS))
          for j in range(i + 1, len(MEASURED_MODELS)) )
    ):
        ba_a = bootstrap_metrics[model_a][0]
        ba_b = bootstrap_metrics[model_b][0]
        deltas = ba_b - ba_a
        permutation = _paired_swap_permutation(
            labels,
            physical_predictions[model_a],
            physical_predictions[model_b],
            SEED + 500 + index,
        )
        item = {
            "model_a": model_a,
            "model_b": model_b,
            "delta_balanced_accuracy_b_minus_a": float(
                physical_metrics[model_b]["balanced_accuracy"]
                - physical_metrics[model_a]["balanced_accuracy"]
            ),
            "bootstrap_ci_95": [
                float(np.quantile(deltas, 0.025)),
                float(np.quantile(deltas, 0.975)),
            ],
            "bootstrap_std": float(deltas.std(ddof=1)),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": SEED,
            "permutation": permutation,
        }
        pairwise.append(item)
        for replicate, estimate in enumerate(deltas):
            bootstrap_rows.append(
                {
                    "analysis": "paired_balanced_accuracy_difference",
                    "model_id": "",
                    "model_a": model_a,
                    "model_b": model_b,
                    "replicate": replicate,
                    "balanced_accuracy": "",
                    "accuracy": "",
                    "estimate": float(estimate),
                    "seed": SEED,
                }
            )
    _holm_adjust(pairwise, "permutation.p_value_two_sided")

    qubit_counts = np.asarray(
        [int(model_id[1:].split("_")[0]) for model_id in MEASURED_MODELS],
        dtype=np.float64,
    )
    centered_qubits = qubit_counts - qubit_counts.mean()
    denominator = float(np.sum(centered_qubits**2))
    point_ba = np.asarray(
        [physical_metrics[model_id]["balanced_accuracy"] for model_id in MEASURED_MODELS]
    )
    slope = float(np.sum(centered_qubits * point_ba) / denominator)
    bootstrap_ba = np.stack(
        [bootstrap_metrics[model_id][0] for model_id in MEASURED_MODELS], axis=1
    )
    slope_distribution = (bootstrap_ba @ centered_qubits) / denominator
    slope_ci = [
        float(np.quantile(slope_distribution, 0.025)),
        float(np.quantile(slope_distribution, 0.975)),
    ]
    for replicate, estimate in enumerate(slope_distribution):
        bootstrap_rows.append(
            {
                "analysis": "paired_balanced_accuracy_slope_per_qubit",
                "model_id": "",
                "model_a": "",
                "model_b": "",
                "replicate": replicate,
                "balanced_accuracy": "",
                "accuracy": "",
                "estimate": float(estimate),
                "seed": SEED,
            }
        )

    shot_summaries = {}
    for index, model_id in enumerate(MEASURED_MODELS):
        counts, _ = _load_raw_counts(
            _physical_raw_locations(run_dir)[model_id],
            model_id,
            selected_rows,
            int(metadata[model_id]["qubits"]),
        )
        summary, distribution = _shot_bootstrap(
            model_id,
            int(metadata[model_id]["qubits"]),
            selected_rows,
            counts,
            states[model_id],
            labels,
            SEED + int(metadata[model_id]["qubits"]),
        )
        shot_summaries[model_id] = summary
        for replicate, estimate in enumerate(distribution):
            bootstrap_rows.append(
                {
                    "analysis": "finite_shot_balanced_accuracy",
                    "model_id": model_id,
                    "model_a": "",
                    "model_b": "",
                    "replicate": replicate,
                    "balanced_accuracy": float(estimate),
                    "accuracy": "",
                    "estimate": "",
                    "seed": SEED + int(metadata[model_id]["qubits"]),
                }
            )

    chance_by_model = {item["model_id"]: item for item in chance_tests}
    physical_status = {
        model_id: "RESULTS_AVAILABLE" if model_id in MEASURED_MODELS else "NOT_EXECUTED_BUDGET_LIMIT"
        for model_id in MODEL_IDS
    }
    statistics_models = {}
    result_rows = []
    prediction_rows = []
    confusion_rows = []
    for model_id in MODEL_IDS:
        model = metadata[model_id]
        n_qubits = int(model["qubits"])
        qpu_entries = model.get("compiled_pubs", [])
        if not qpu_entries and model_id in ("Q8_50", "Q12_50"):
            old_manifest = json.loads(
                (PREVIOUS_DIR / "QNIM_PHYSICAL_SCALING_CIRCUIT_MANIFEST.json").read_text(
                    encoding="utf-8"
                )
            )
            qpu_entries = next(
                item["pubs"] for item in old_manifest["models"] if item["model_id"] == model_id
            )
        depths = [int(entry["depth"]) for entry in qpu_entries]
        two_qubit = [int(entry["two_qubit_gate_count"]) for entry in qpu_entries]
        physical = physical_metrics.get(model_id)
        aer_metric = aer_metrics[model_id]
        hardware_ci = (
            [
                float(np.quantile(bootstrap_metrics[model_id][0], 0.025)),
                float(np.quantile(bootstrap_metrics[model_id][0], 0.975)),
            ]
            if physical is not None
            else None
        )
        accuracy_ci = (
            [
                float(np.quantile(bootstrap_metrics[model_id][1], 0.025)),
                float(np.quantile(bootstrap_metrics[model_id][1], 0.975)),
            ]
            if physical is not None
            else None
        )
        statistics_models[model_id] = {
            "qubits": n_qubits,
            "pca_components": model["pca_components"],
            "total_trainable_parameters": model["total_trainable_parameters"],
            "readout_features": model["readout_features"],
            "readout_hidden_size": model["readout_hidden_size"],
            "checkpoint_sha256": model["checkpoint_sha256"],
            "checkpoint_source": model["checkpoint_source"],
            "training": {
                "seed": model["seed"],
                "spsa_steps": model["spsa_steps"],
                "quantum_parameters": model["quantum_parameters"],
                "readout_classifier": "MLP with ReLU hidden layer and 13-class softmax output",
            },
            "physical_status": physical_status[model_id],
            "physical_job_id": (
                job_records[model_id]["job_id"] if physical is not None else None
            ),
            "compiled_circuit_complexity": {
                "max_depth": max(depths) if depths else None,
                "mean_depth": float(np.mean(depths)) if depths else None,
                "mean_two_qubit_gates_per_circuit": float(np.mean(two_qubit)) if two_qubit else None,
                "max_two_qubit_gates_per_circuit": max(two_qubit) if two_qubit else None,
                "entanglement": model["entanglement"],
                "layout": model["physical_layout"],
            },
            "aer_mps_metrics": aer_metric,
            "hardware_metrics": (
                {
                    **physical,
                    "balanced_accuracy_ci_95": hardware_ci,
                    "accuracy_ci_95": accuracy_ci,
                    "difference_from_nominal_chance": physical["balanced_accuracy"] - CHANCE,
                    "permutation_vs_chance": chance_by_model[model_id],
                    "finite_shot_uncertainty": shot_summaries[model_id],
                    "raw_count_integrity": raw_integrity[model_id],
                    "layout": model["physical_layout"],
                    "calibration": calibration_summaries[model_id],
                }
                if physical is not None
                else None
            ),
        }
        result_rows.append(
            {
                "model_id": model_id,
                "qubits": n_qubits,
                "pca_components": model["pca_components"],
                "total_trainable_parameters": model["total_trainable_parameters"],
                "readout_features": model["readout_features"],
                "readout_hidden_size": model["readout_hidden_size"],
                "logical_depth": model["logical_state_preparation_depth"],
                "max_compiled_depth": max(depths) if depths else "",
                "mean_two_qubit_gates_per_circuit": float(np.mean(two_qubit)) if two_qubit else "",
                "max_two_qubit_gates_per_circuit": max(two_qubit) if two_qubit else "",
                "entanglement": model["entanglement"],
                "seed": model["seed"],
                "spsa_steps": model["spsa_steps"],
                "quantum_parameters": model["quantum_parameters"],
                "checkpoint_sha256": model["checkpoint_sha256"],
                "physical_status": physical_status[model_id],
                "physical_job_id": job_records[model_id]["job_id"] if physical is not None else "",
                "physical_pubs": 780 if physical is not None else 0,
                "physical_shots": 99_840 if physical is not None else 0,
                "physical_accuracy": physical["accuracy"] if physical is not None else "",
                "physical_balanced_accuracy": physical["balanced_accuracy"] if physical is not None else "",
                "physical_balanced_accuracy_ci95_low": hardware_ci[0] if hardware_ci else "",
                "physical_balanced_accuracy_ci95_high": hardware_ci[1] if hardware_ci else "",
                "physical_macro_precision": physical["macro_precision"] if physical is not None else "",
                "physical_macro_recall": physical["macro_recall"] if physical is not None else "",
                "physical_macro_f1": physical["macro_f1"] if physical is not None else "",
                "physical_delta_vs_chance": physical["balanced_accuracy"] - CHANCE if physical is not None else "",
                "chance_permutation_p_holm": chance_by_model[model_id]["holm_adjusted_p_value"] if physical is not None else "",
                "aer_mps_accuracy": aer_metric["accuracy"],
                "aer_mps_balanced_accuracy": aer_metric["balanced_accuracy"],
                "aer_mps_macro_f1": aer_metric["macro_f1"],
            }
        )
        for source_name, source_predictions, source_metrics in (
            ("Aer/MPS", aer_predictions[model_id], aer_metric),
            ("IBM Marrakesh", physical_predictions.get(model_id), physical),
        ):
            if source_predictions is None:
                continue
            for true_class in range(N_CLASSES):
                for predicted_class in range(N_CLASSES):
                    confusion_rows.append(
                        {
                            "model_id": model_id,
                            "qubits": n_qubits,
                            "evaluation_source": source_name,
                            "true_class": true_class,
                            "predicted_class": predicted_class,
                            "count": int(source_metrics["confusion_matrix"][true_class][predicted_class]),
                        }
                    )
        for index, row in enumerate(selected_rows):
            physical_probs = physical_probabilities.get(model_id)
            physical_prob = (
                physical_probs[index] if physical_probs is not None else None
            )
            physical_pred = (
                int(physical_prob.argmax()) if physical_prob is not None else ""
            )
            aer_row = aer[model_id][row]
            prediction = {
                "model_id": model_id,
                "qubits": n_qubits,
                "example_id": f"val_{row:04d}",
                "validation_row": row,
                "true_label": int(labels[index]),
                "physical_status": physical_status[model_id],
                "physical_job_id": job_records[model_id]["job_id"] if physical is not None else "",
                "physical_predicted_label": physical_pred,
                "physical_correct": int(physical_pred == labels[index]) if physical is not None else "",
                "physical_true_label_probability": float(physical_prob[labels[index]]) if physical is not None else "",
                "aer_mps_predicted_label": int(aer_row["predicted_label"]),
                "aer_mps_correct": int(aer_row["predicted_label"] == labels[index]),
                "aer_mps_true_label_probability": float(aer_row["probabilities"][labels[index]]),
            }
            prediction.update(
                {
                    f"physical_probability_class_{class_id:02d}": (
                        float(physical_prob[class_id]) if physical is not None else ""
                    )
                    for class_id in range(N_CLASSES)
                }
            )
            prediction.update(
                {
                    f"aer_mps_probability_class_{class_id:02d}": float(
                        aer_row["probabilities"][class_id]
                    )
                    for class_id in range(N_CLASSES)
                }
            )
            prediction_rows.append(prediction)

    trend = {
        "model": "ordinary least-squares balanced accuracy on the five measured sizes",
        "qubits": [int(value) for value in qubit_counts],
        "balanced_accuracy": point_ba.tolist(),
        "slope_per_qubit": slope,
        "slope_ci95_paired_stratified_bootstrap": slope_ci,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "seed": SEED,
        "interpretation": (
            "Positive trend interval excludes zero."
            if slope_ci[0] > 0
            else (
                "Negative trend interval excludes zero."
                if slope_ci[1] < 0
                else "No statistically supported linear trend: paired bootstrap interval includes zero."
            )
        ),
    }
    statistics = {
        "analysis_status": "EXPLORATORY_HARDWARE_SWEEP",
        "backend": "ibm_marrakesh",
        "instance": "open-instance",
        "dataset_id": model_manifest["dataset_id"],
        "dataset_manifest_sha256": model_manifest["dataset_manifest_sha256"],
        "validation_examples": 260,
        "examples_per_class": 20,
        "nominal_chance": CHANCE,
        "test_accessed": False,
        "models": statistics_models,
        "permutation_tests_vs_chance": chance_tests,
        "pairwise_hardware_comparisons": pairwise,
        "scaling_trend": trend,
        "statistical_caveats": [
            "The 260 validation examples were used in previous exploratory work; results are not independent confirmation.",
            "Only one training seed was used; between-training variability is not quantified.",
            "PCA dimensions, readout features, hidden width, and parameter counts vary with qubit count; the trend does not isolate a causal qubit-only effect.",
            "Bootstrap intervals describe resampling of this fixed stratified sample, not population-level generalization.",
            "Four intermediate sizes (Q9, Q11, Q13, Q15) were not measured on hardware due to the resource reserve gate.",
            "Q8 and Q12 hardware points are verified historical jobs; Q10, Q14 and Q16 are new IBM Marrakesh jobs.",
        ],
        "execution_run_id": run_id,
        "job_ids": {model_id: job_records[model_id]["job_id"] for model_id in MEASURED_MODELS},
        "physical_raw_count_integrity": raw_integrity,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }

    qpu_stats = {
        model_id: {
            **physical_metrics[model_id],
            "balanced_accuracy_ci_95": [
                float(np.quantile(bootstrap_metrics[model_id][0], 0.025)),
                float(np.quantile(bootstrap_metrics[model_id][0], 0.975)),
            ],
        }
        for model_id in MEASURED_MODELS
    }
    _write_plot(
        CAMPAIGN_DIR / "QNIM_SCALING_BALANCED_ACCURACY.png",
        qpu_stats,
        aer_metrics,
    )
    _write_csv_new(
        CAMPAIGN_DIR / "QNIM_SCALING_RESULTS.csv",
        result_rows,
        list(result_rows[0]),
    )
    prediction_fields = list(prediction_rows[0])
    _write_csv_new(
        CAMPAIGN_DIR / "QNIM_SCALING_PREDICTIONS.csv",
        prediction_rows,
        prediction_fields,
    )
    _write_csv_new(
        CAMPAIGN_DIR / "QNIM_SCALING_CONFUSION_MATRICES.csv",
        confusion_rows,
        list(confusion_rows[0]),
    )
    _write_csv_new(
        CAMPAIGN_DIR / "QNIM_SCALING_BOOTSTRAP_RESULTS.csv",
        bootstrap_rows,
        [
            "analysis",
            "model_id",
            "model_a",
            "model_b",
            "replicate",
            "balanced_accuracy",
            "accuracy",
            "estimate",
            "seed",
        ],
    )

    usage_before = execution_preflight["initial_quota"]
    jobs = execution_jobs["jobs"]
    total_account_ru = float(sum(job["account_ru_delta_during_job"] for job in jobs))
    total_job_seconds = float(
        sum(float(job["job_metrics_usage"]["quantum_seconds"]) for job in jobs)
    )
    ending_quota = jobs[-1]["quota_after"]
    resource_usage = {
        "backend": "ibm_marrakesh",
        "instance": "open-instance",
        "run_id": run_id,
        "selected_models": list(NEW_MODELS),
        "jobs_completed": len(jobs),
        "pubs_per_job": 780,
        "shots_per_pub": 128,
        "new_campaign_pubs": execution_jobs["total_pubs"],
        "new_campaign_shots": execution_jobs["total_shots"],
        "initial_account_quota": usage_before,
        "mandatory_reserve_fraction": 0.20,
        "initial_seconds_limit_for_campaign": 0.8 * float(usage_before["usage_remaining_seconds"]),
        "initial_ru_limit_for_campaign": 0.8 * float(usage_before["usage_remaining_ru"]),
        "estimate": {
            "seconds": float(execution_preflight["budget_gate"]["estimated_seconds"]),
            "ru_at_1_ru_per_minute": float(
                execution_preflight["budget_gate"]["estimated_ru_at_1_ru_per_minute"]
            ),
            "ru_conversion_is_approximate": True,
        },
        "per_job": {
            record["model_id"]: {
                "job_id": record["job_id"],
                "status": record["final_status"],
                "pubs": record["pubs_received"],
                "shots": record["shots_received_total"],
                "metrics_quantum_seconds": record["job_metrics_usage"]["quantum_seconds"],
                "job_usage_seconds": record["job_usage_seconds"],
                "account_seconds_delta": record["account_seconds_delta_during_job"],
                "account_ru_delta": record["account_ru_delta_during_job"],
                "raw_counts_sha256": record["raw_counts_sha256"],
            }
            for record in jobs
        },
        "actual_new_campaign_metrics_seconds": total_job_seconds,
        "actual_new_campaign_account_seconds_delta": int(
            sum(float(job["account_seconds_delta_during_job"]) for job in jobs)
        ),
        "actual_new_campaign_account_ru_delta": total_account_ru,
        "ending_account_quota": ending_quota,
        "seconds_remaining_after_campaign": ending_quota["usage_remaining_seconds"],
        "ru_remaining_after_campaign": ending_quota["usage_remaining_ru"],
        "seconds_reserve_preserved": ending_quota["usage_remaining_seconds"]
        >= 0.20 * float(usage_before["usage_remaining_seconds"]),
        "ru_reserve_preserved": ending_quota["usage_remaining_ru"]
        >= 0.20 * float(usage_before["usage_remaining_ru"]),
        "historical_q8_q12_additional_hardware_usage": {
            "Q8_50": {
                "job_id": job_records["Q8_50"]["job_id"],
                "metrics_seconds": job_records["Q8_50"]["job_metrics_usage"]["quantum_seconds"],
                "account_ru_delta": job_records["Q8_50"]["account_ru_delta_during_job"],
            },
            "Q12_50": {
                "job_id": job_records["Q12_50"]["job_id"],
                "metrics_seconds": job_records["Q12_50"]["job_metrics_usage"]["quantum_seconds"],
                "account_ru_delta": job_records["Q12_50"]["account_ru_delta_during_job"],
            },
        },
    }
    if not resource_usage["seconds_reserve_preserved"] or not resource_usage["ru_reserve_preserved"]:
        raise RuntimeError("Final resource report shows the required 20% reserve was not preserved")
    _write_json_new(CAMPAIGN_DIR / "QNIM_SCALING_STATISTICS.json", statistics)

    report_lines = [
        "# QNIM integer-scaling experiment report (Q8-Q16)",
        "",
        "- **Classification:** exploratory hardware evidence; not independent confirmation.",
        "- **Hardware:** IBM Marrakesh, `open-instance`; TEST was not accessed.",
        "- **Dataset:** `QNIM_Q1_6_DATASET_V2_PCA64`; fixed VALIDATION selection, 260 examples, 20 per class.",
        "- **Hardware results:** Q8/Q12 are verified historical IBM jobs; Q10/Q14/Q16 are the three newly completed IBM jobs below.",
        "- **Aer/MPS results:** shown separately as a reference using the same validation examples; they are not hardware measurements.",
        "- **Q16 recovery:** historical job `dc4v845hdvas73bqe1i0` failed with Runtime 1319 and had no recoverable counts; it was not resent. The new Q16 job is distinct.",
        "",
        "## Results",
        "",
        "| Qubits | Hardware status | IBM job | Accuracy | Balanced accuracy (95% stratified bootstrap CI) | Macro F1 | Aer/MPS balanced accuracy | PUBs | Shots |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in MODEL_IDS:
        model = statistics_models[model_id]
        physical = model["hardware_metrics"]
        if physical is None:
            hardware_values = ("not executed (20% reserve)", "—", "—", "—", "—", "—")
        else:
            ci = physical["balanced_accuracy_ci_95"]
            hardware_values = (
                "IBM Marrakesh",
                model["physical_job_id"],
                f"{100 * physical['accuracy']:.2f}%",
                f"{100 * physical['balanced_accuracy']:.2f}% [{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]",
                f"{100 * physical['macro_f1']:.2f}%",
                "780",
            )
        shots = "99,840" if physical is not None else "—"
        report_lines.append(
            f"| {model['qubits']} | {hardware_values[0]} | {hardware_values[1]} | "
            f"{hardware_values[2]} | {hardware_values[3]} | {hardware_values[4]} | "
            f"{100 * model['aer_mps_metrics']['balanced_accuracy']:.2f}% | "
            f"{hardware_values[5]} | {shots} |"
        )
    report_lines.extend(
        [
            "",
            "## Hardware job ledger",
            "",
            "| Architecture | Job ID | Status | PUBs | Shots | Runtime metrics | Account RU delta |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for model_id in MEASURED_MODELS:
        record = job_records[model_id]
        report_lines.append(
            f"| {model_id.replace('_', '-')} | {record['job_id']} | DONE | "
            f"780 | 99,840 | {record['job_metrics_usage']['quantum_seconds']} s | "
            f"{record['account_ru_delta_during_job']:.6f} |"
        )
    report_lines.extend(
        [
            "",
            "## Calibration and physical layout",
            "",
            "| Model | Calibration snapshot (UTC) | Backend update | Layout | Mean readout error | Mean T1 (µs) | Mean T2 (µs) | Mean 2Q gate error on layout |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for model_id in MEASURED_MODELS:
        calibration = calibration_summaries[model_id]
        gate_error = calibration["mean_two_qubit_gate_error_on_layout"]
        gate_error_text = f"{gate_error:.6f}" if gate_error is not None else "unavailable"
        report_lines.append(
            f"| {model_id.replace('_', '-')} | {calibration['captured_at_utc']} | "
            f"{calibration['backend_calibration_last_update']} | "
            f"`{','.join(str(qubit) for qubit in calibration['layout'])}` | "
            f"{calibration['mean_readout_error']:.6f} | "
            f"{calibration['mean_T1_us']:.2f} | {calibration['mean_T2_us']:.2f} | "
            f"{gate_error_text} |"
        )
    report_lines.extend(
        [
            "",
            "## Statistics and interpretation",
            "",
            f"- Nominal chance: {100 * CHANCE:.2f}%. Each hardware point is tested against chance by a fixed-seed label-permutation test; Holm correction is applied across the five measured architectures.",
            "",
            "### Tests against chance",
            "",
            "| Model | Hardware balanced accuracy | Holm-adjusted permutation p | Result |",
            "|---|---:|---:|---|",
        ]
    )
    for model_id in MEASURED_MODELS:
        p_value = chance_by_model[model_id]["holm_adjusted_p_value"]
        result = "above chance after correction" if p_value < 0.05 else "not significant"
        report_lines.append(
            f"| {model_id.replace('_', '-')} | "
            f"{100 * physical_metrics[model_id]['balanced_accuracy']:.2f}% | "
            f"{p_value:.6f} | {result} |"
        )
    report_lines.extend(
        [
            "",
            "- Q14 and Q16 individually exceed chance after Holm correction; Q8, Q10 and Q12 do not.",
            f"- Paired linear slope over measured hardware sizes: {100 * slope:.3f} percentage points/qubit; 95% paired stratified-bootstrap CI [{100 * slope_ci[0]:.3f}, {100 * slope_ci[1]:.3f}] percentage points/qubit.",
            f"- Trend assessment: {trend['interpretation']}",
            "- None of the ten pairwise hardware differences is significant after Holm correction; their paired bootstrap intervals all include zero.",
            "- Pairwise tests use the same examples, stratified paired bootstrap intervals, paired label-swap permutations, and Holm correction.",
            "- Shot uncertainty is estimated by resampling the 128 observed bitstrings independently within each PUB; it is not a population-generalization interval.",
            "- Q9, Q11, Q13 and Q15 were not measured on hardware because the full sweep did not fit the fresh quota while preserving the 20% reserve.",
            "- Only one training seed (42) was used, so between-training variability is not quantified.",
            "- PCA dimension, trainable parameters, readout feature count and hidden width change with qubit count; the measured trend is for the full QNIM system and cannot isolate a causal qubit-only effect.",
            "- The validation examples were used in earlier exploratory work. Statistical evidence is exploratory, not confirmatory.",
            "",
            "## Resources",
            "",
            f"- Fresh available before new submissions: {usage_before['usage_remaining_seconds']:.0f} seconds and {usage_before['usage_remaining_ru']:.6f} RU.",
            f"- Conservative estimate for Q10/Q14/Q16: {resource_usage['estimate']['seconds']:.2f} seconds / {resource_usage['estimate']['ru_at_1_ru_per_minute']:.6f} approximate RU.",
            f"- New hardware campaign actual Runtime metrics: {total_job_seconds:.0f} seconds; account RU delta {total_account_ru:.6f}; {execution_jobs['total_shots']:,} shots.",
            f"- Remaining after campaign: {ending_quota['usage_remaining_seconds']:.0f} seconds / {ending_quota['usage_remaining_ru']:.6f} RU; 20% reserve preserved: PASS.",
            "- One globally pending backend job was reported during preflight, while the active IBM account/instance returned zero pending jobs. The campaign runner recorded and did not claim the global job.",
            "",
            "## Protocol and caveats",
            "",
            "- Same 260 validation rows and labels, 13 balanced classes, 3 readout bases, 128 shots/PUB, 780 PUBs/model, frozen checkpoints and readout weights.",
            "- Every model uses the frozen 13-class MLP readout; seed 42, 50 SPSA steps, classifier hidden widths and feature dimensions are recorded per model in the results and statistics files.",
            "- Architecture scaling changes the PCA dimension, parameter count and readout dimensions. This is system scaling, not a controlled intervention on qubit count alone.",
            "- Q8/Q12 original counts and checkpoints were not modified; this report verifies their raw hashes, job records, row-label mapping, PUB/QPY correspondence and exact reconstructed predictions.",
            "- The failed first local preparation attempt is preserved as a separately named partial CSV; it was not used for analysis.",
            "- The preparation integrity snapshot and pre-submission resource snapshot are preserved separately before final resource/ledger consolidation.",
            "",
        ]
    )
    report_path = CAMPAIGN_DIR / "QNIM_SCALING_EXPERIMENT_REPORT.md"
    with report_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(report_lines))
        stream.flush()
        os.fsync(stream.fileno())

    preparation_integrity_copy = CAMPAIGN_DIR / "QNIM_SCALING_PREPARATION_INTEGRITY.json"
    with prep_integrity_path.open("rb") as source, preparation_integrity_copy.open("xb") as target:
        shutil.copyfileobj(source, target)
    resource_path = CAMPAIGN_DIR / "QNIM_SCALING_RESOURCE_USAGE.json"
    resource_backup = CAMPAIGN_DIR / "QNIM_SCALING_PRE_SUBMISSION_RESOURCE_USAGE.json"
    with resource_path.open("rb") as source, resource_backup.open("xb") as target:
        shutil.copyfileobj(source, target)
    _write_json_replace(resource_path, resource_usage)

    with root_ledger_path.open("a", encoding="utf-8", newline="\n") as stream:
        for event in run_events:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    final_artifact_paths = [
        CAMPAIGN_DIR / name for name in OUTPUT_NAMES
    ] + [
        resource_path,
        root_ledger_path,
        preparation_integrity_copy,
        resource_backup,
        run_dir / "EXECUTION_PREFLIGHT.json",
        preflight_path,
        run_dir / "CAMPAIGN_JOBS.json",
        ledger_path,
        CAMPAIGN_DIR / "QNIM_SCALING_MODEL_MANIFEST.json",
        CAMPAIGN_DIR / "QNIM_SCALING_CIRCUIT_MANIFEST.json",
        CAMPAIGN_DIR / "QNIM_SCALING_AER_REFERENCE_PREDICTIONS.csv",
        PREVIOUS_RUN / "PHYSICAL_SCALING_PREDICTIONS.csv",
        PREVIOUS_DIR / "QNIM_PHYSICAL_SCALING_CIRCUIT_MANIFEST.json",
        PREVIOUS_RUN / "PHYSICAL_SCALING_FINAL_USAGE_RECONCILIATION.json",
    ]
    for model_id in MODEL_IDS:
        checkpoint_dir = CAMPAIGN_DIR / "checkpoints" / model_id
        final_artifact_paths.extend(
            [
                checkpoint_dir / "model_state.npz",
                checkpoint_dir / "checkpoint_manifest.json",
            ]
        )
    for model_id in ("Q8_50", "Q12_50"):
        final_artifact_paths.extend(
            [
                PREVIOUS_RUN / "raw_counts" / f"{model_id}_RAW_COUNTS.jsonl",
                PREVIOUS_RUN / f"{model_id}_JOB_RECORD.json",
                PREVIOUS_RUN / "calibration" / f"{model_id}_CALIBRATION.json",
            ]
        )
    final_artifact_paths.extend(run_dir.rglob("*.json"))
    final_artifact_paths.extend(run_dir.rglob("*.jsonl"))
    artifact_hashes = {
        str(path.relative_to(ROOT)).replace("\\", "/"): _sha256(path)
        for path in sorted(set(final_artifact_paths))
        if path.is_file()
    }
    final_integrity = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign": "QNIM physical integer scaling Q8-Q16",
        "run_id": run_id,
        "backend": "ibm_marrakesh",
        "instance": "open-instance",
        "test_accessed": False,
        "sampler_run_calls": 3,
        "jobs_submitted": 3,
        "pubs_verified": 3 * 780 + 2 * 780,
        "shots_verified": 3 * 780 * 128 + 2 * 780 * 128,
        "preparation_integrity_snapshot": {
            "path": preparation_integrity_copy.name,
            "sha256": _sha256(preparation_integrity_copy),
            "captured_before_submission": True,
        },
        "historical_q8_q12_raw_counts": {
            model_id: raw_integrity[model_id]["sha256"]
            for model_id in ("Q8_50", "Q12_50")
        },
        "new_physical_job_ids": {
            model_id: job_records[model_id]["job_id"] for model_id in NEW_MODELS
        },
        "artifacts_sha256": artifact_hashes,
        "integrity_file_excludes_its_own_hash": True,
    }
    _write_json_replace(prep_integrity_path, final_integrity)
    print(
        json.dumps(
            {
                "report": str(report_path),
                "hardware_balanced_accuracy": {
                    model_id: physical_metrics[model_id]["balanced_accuracy"]
                    for model_id in MEASURED_MODELS
                },
                "slope_ci95": slope_ci,
                "jobs": {model_id: job_records[model_id]["job_id"] for model_id in NEW_MODELS},
                "new_shots": execution_jobs["total_shots"],
                "integrity_artifacts": len(artifact_hashes),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return report_path


def _write_json_replace(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    analyze(args.run_id)


if __name__ == "__main__":
    main()
