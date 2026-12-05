"""Analyze Q18-Q32 hardware results and create an immutable combined report."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_qnim_integer_scaling_campaign as previous_analysis  # noqa: E402
import analyze_qnim_physical_scaling_postmortem as physical_analysis  # noqa: E402
import prepare_qnim_integer_scaling as integer  # noqa: E402
import prepare_qnim_physical_scaling as physical  # noqa: E402
from prepare_qnim_q18_q32_extension import (  # noqa: E402
    MODEL_IDS as PREPARED_MODELS,
    OUTPUT_ROOT,
    _audit_previous_campaign,
)
from run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    N_CLASSES,
    READOUT_BASES,
    _head_probabilities,
    counts_to_readout,
)
from train_qnim_q8_hw_v1 import _array_sha256  # noqa: E402

PREVIOUS_DIR = integer.CAMPAIGN_DIR
MODEL_IDS = tuple(f"Q{n}_50" for n in range(8, 17)) + PREPARED_MODELS
OLD_MEASURED_MODELS = ("Q8_50", "Q10_50", "Q12_50", "Q14_50", "Q16_50")
ANALYSIS_SEED = 20261128
BOOTSTRAP_REPLICATES = previous_analysis.BOOTSTRAP_REPLICATES
PERMUTATION_REPLICATES = previous_analysis.PERMUTATION_REPLICATES
CHANCE = 1.0 / N_CLASSES
NEW_OUTPUTS = (
    "QNIM_SCALING_EXPERIMENT_REPORT.md",
    "QNIM_SCALING_RESULTS.csv",
    "QNIM_SCALING_PREDICTIONS.csv",
    "QNIM_SCALING_CONFUSION_MATRICES.csv",
    "QNIM_SCALING_STATISTICS.json",
    "QNIM_SCALING_BOOTSTRAP_RESULTS.csv",
    "QNIM_SCALING_BALANCED_ACCURACY.png",
)


def _read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def _write_csv_new(
    path: Path, rows: list[dict[str, Any]], fieldnames: list[str]
) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def _write_json_replace(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _append_ledger(path: Path, event: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _verify_preparation_files(integrity: dict[str, Any]) -> None:
    files = integrity.get("files_sha256")
    if not isinstance(files, dict) or not files:
        raise ValueError("Preparation file hashes are missing")
    for relative, expected in files.items():
        path = OUTPUT_ROOT / Path(relative)
        if not path.is_file() or integer._sha256(path) != expected:
            raise ValueError(f"Prepared artifact changed before analysis: {relative}")


def _load_run() -> tuple[Path | None, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    execution_root = OUTPUT_ROOT / "executions"
    run_dirs = [
        path
        for path in execution_root.iterdir()
        if path.is_dir() and (path / "SUBMISSION_LEDGER.jsonl").is_file()
    ]
    if len(run_dirs) > 1:
        raise RuntimeError("Multiple execution ledgers exist; reconcile before analysis")
    if not run_dirs:
        return None, [], {}

    run_dir = run_dirs[0]
    with (run_dir / "SUBMISSION_LEDGER.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    records = {}
    for model_id in PREPARED_MODELS:
        path = run_dir / f"{model_id}_JOB_RECORD.json"
        if path.is_file():
            records[model_id] = json.loads(path.read_text(encoding="utf-8"))
    return run_dir, events, records


def _load_new_counts(
    run_dir: Path,
    model_id: str,
    model: dict[str, Any],
    record: dict[str, Any],
    selected_rows: list[int],
    labels_by_row: dict[int, int],
) -> tuple[dict[tuple[int, str], dict[str, int]], dict[str, Any]]:
    n_qubits = int(model["qubits"])
    pubs = sorted(model["compiled_pubs"], key=lambda item: int(item["pub_index"]))
    expected = [(row, basis) for row in selected_rows for basis in READOUT_BASES]
    if len(pubs) != physical.PUBS_PER_MODEL:
        raise ValueError(f"{model_id} compiled manifest does not contain 780 PUBs")
    if [
        (int(pub["validation_row"]), pub["basis"]) for pub in pubs
    ] != expected:
        raise ValueError(f"{model_id} compiled PUB order differs from frozen validation")

    raw_path = run_dir / "raw_counts" / f"{model_id}_RAW_COUNTS.jsonl"
    if (
        record.get("model_id") != model_id
        or record.get("final_status") not in ("JobStatus.DONE", "DONE")
        or record.get("pubs_received") != physical.PUBS_PER_MODEL
        or record.get("shots_received_total") != physical.PUBS_PER_MODEL * physical.SHOTS
        or not raw_path.is_file()
        or integer._sha256(raw_path) != record.get("raw_counts_sha256")
    ):
        raise ValueError(f"{model_id} job record or raw-count hash is invalid")

    result: dict[tuple[int, str], dict[str, int]] = {}
    with raw_path.open(encoding="utf-8") as stream:
        for line in stream:
            source = json.loads(line)
            index = int(source["pub_index"])
            if not 0 <= index < len(pubs):
                raise ValueError(f"{model_id} has an out-of-range PUB index")
            pub = pubs[index]
            row = int(source["validation_row"])
            basis = source["basis"]
            counts = {str(bits): int(value) for bits, value in source["counts"].items()}
            if (
                source["model_id"] != model_id
                or source["job_id"] != record["job_id"]
                or row != int(pub["validation_row"])
                or basis != pub["basis"]
                or source["example_id"] != f"val_{row:04d}"
                or int(source["true_label"]) != labels_by_row[row]
                or int(source["class_id"]) != labels_by_row[row]
                or source["qpy_sha256"] != pub["qpy_sha256"]
                or source["shots_requested"] != physical.SHOTS
                or source["shots_observed"] != physical.SHOTS
                or any(value < 0 for value in counts.values())
                or sum(counts.values()) != physical.SHOTS
                or any(
                    len(bits) != n_qubits or not set(bits).issubset({"0", "1"})
                    for bits in counts
                )
                or (row, basis) in result
            ):
                raise ValueError(f"{model_id} raw-count provenance failed at PUB {index}")
            result[(row, basis)] = counts
    if set(result) != set(expected) or len(result) != physical.PUBS_PER_MODEL:
        raise ValueError(f"{model_id} does not contain exactly 780 unique PUBs")
    return result, {
        "job_id": record["job_id"],
        "raw_counts_sha256": record["raw_counts_sha256"],
        "raw_counts_file": str(raw_path.relative_to(OUTPUT_ROOT)).replace("\\", "/"),
        "pubs_verified": len(result),
        "shots_verified": sum(sum(counts.values()) for counts in result.values()),
    }


def _load_new_aer(
    selected_rows: list[int], labels_by_row: dict[int, int]
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, dict[int, int]]]:
    path = OUTPUT_ROOT / "QNIM_SCALING_AER_REFERENCE_PREDICTIONS.csv"
    probabilities: dict[str, dict[int, np.ndarray]] = {
        model_id: {} for model_id in PREPARED_MODELS
    }
    labels: dict[str, dict[int, int]] = {model_id: {} for model_id in PREPARED_MODELS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            model_id = row["model_id"]
            validation_row = int(row["validation_row"])
            if model_id not in probabilities or validation_row not in selected_rows:
                raise ValueError("Aer/MPS reference has an unexpected model or row")
            if validation_row in probabilities[model_id]:
                raise ValueError("Aer/MPS reference contains a duplicate validation row")
            if int(row["true_label"]) != labels_by_row[validation_row]:
                raise ValueError("Aer/MPS reference label differs from frozen dataset")
            vector = np.asarray(
                [
                    float(row[f"probability_class_{class_id:02d}"])
                    for class_id in range(N_CLASSES)
                ],
                dtype=np.float64,
            )
            if not np.isfinite(vector).all() or not np.isclose(vector.sum(), 1.0):
                raise ValueError("Aer/MPS reference probabilities are invalid")
            probabilities[model_id][validation_row] = vector
            labels[model_id][validation_row] = labels_by_row[validation_row]
    for model_id in PREPARED_MODELS:
        if set(probabilities[model_id]) != set(selected_rows):
            raise ValueError(f"{model_id} Aer/MPS reference is incomplete")
    return probabilities, labels


def _calculated_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    predictions = probabilities.argmax(axis=1)
    metrics = previous_analysis._metrics(labels, predictions, probabilities)
    metrics["macro_f1"] = float(
        np.mean([item["f1"] for item in metrics["per_class"]])
    )
    return predictions, metrics


def _new_prediction_rows(
    model_id: str,
    n_qubits: int,
    selected_rows: list[int],
    labels_by_row: dict[int, int],
    aer_probabilities: np.ndarray,
    physical_probabilities: np.ndarray | None,
    job_id: str | None,
    status: str,
) -> list[dict[str, Any]]:
    aer_predictions = aer_probabilities.argmax(axis=1)
    physical_predictions = (
        physical_probabilities.argmax(axis=1)
        if physical_probabilities is not None
        else None
    )
    rows = []
    for index, validation_row in enumerate(selected_rows):
        true_label = labels_by_row[validation_row]
        physical_prob = (
            physical_probabilities[index]
            if physical_probabilities is not None
            else None
        )
        physical_pred = (
            int(physical_predictions[index])
            if physical_predictions is not None
            else ""
        )
        aer_prob = aer_probabilities[index]
        record = {
            "model_id": model_id,
            "qubits": n_qubits,
            "example_id": f"val_{validation_row:04d}",
            "validation_row": validation_row,
            "true_label": true_label,
            "physical_status": status,
            "physical_job_id": job_id or "",
            "physical_predicted_label": physical_pred,
            "physical_correct": (
                int(physical_pred == true_label) if physical_prob is not None else ""
            ),
            "physical_true_label_probability": (
                float(physical_prob[true_label]) if physical_prob is not None else ""
            ),
            "aer_mps_predicted_label": int(aer_predictions[index]),
            "aer_mps_correct": int(aer_predictions[index] == true_label),
            "aer_mps_true_label_probability": float(aer_prob[true_label]),
        }
        for class_id in range(N_CLASSES):
            record[f"physical_probability_class_{class_id:02d}"] = (
                float(physical_prob[class_id]) if physical_prob is not None else ""
            )
            record[f"aer_mps_probability_class_{class_id:02d}"] = float(
                aer_prob[class_id]
            )
        rows.append(record)
    return rows


def _append_confusions(
    rows: list[dict[str, Any]],
    model_id: str,
    n_qubits: int,
    labels: np.ndarray,
    predictions: np.ndarray,
    source: str,
) -> None:
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    for true_class in range(N_CLASSES):
        for predicted_class in range(N_CLASSES):
            rows.append(
                {
                    "model_id": model_id,
                    "qubits": n_qubits,
                    "evaluation_source": source,
                    "true_class": true_class,
                    "predicted_class": predicted_class,
                    "count": int(matrix[true_class, predicted_class]),
                }
            )


def _write_hardware_plot(
    path: Path,
    measured_sizes: list[int],
    metrics: dict[str, dict[str, Any]],
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1500, 900
    left, top, right, bottom = 135, 105, 80, 145
    plot_right, plot_bottom = width - right, height - bottom
    y_max = max(
        15,
        int(
            math.ceil(
                max(
                    metrics[f"Q{size}_50"]["balanced_accuracy_ci_95"][1]
                    for size in measured_sizes
                )
                * 100
                / 5
            )
            * 5
        ),
    )
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=28)
    label = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=16)
    blue = (28, 91, 150)
    gray = (90, 90, 90)

    def point(size: float, score: float) -> tuple[int, int]:
        px = left + round((size - 8) / 24 * (plot_right - left))
        py = plot_bottom - round(score / y_max * (plot_bottom - top))
        return px, py

    draw.text(
        (left, 32),
        "QNIM Q8-Q32: balanced accuracy on IBM Marrakesh only",
        fill="black",
        font=title,
    )
    for tick in range(0, y_max + 1, 5):
        _, y = point(8, tick)
        draw.line((left, y, plot_right, y), fill=(225, 225, 225), width=1)
        draw.text((left - 65, y - 9), f"{tick}%", fill="black", font=small)
    draw.line((left, top, left, plot_bottom), fill="black", width=2)
    draw.line((left, plot_bottom, plot_right, plot_bottom), fill="black", width=2)
    for size in (8, 10, 12, 14, 16, 18, 20, 24, 28, 32):
        x, y = point(size, 0)
        draw.line((x, y, x, y + 7), fill="black", width=2)
        draw.text((x - 8, y + 12), str(size), fill="black", font=small)

    chance_y = point(8, CHANCE * 100)[1]
    for x in range(left, plot_right, 16):
        draw.line((x, chance_y, min(x + 8, plot_right), chance_y), fill=gray, width=2)
    hardware_points = []
    for size in measured_sizes:
        model_id = f"Q{size}_50"
        score = metrics[model_id]["balanced_accuracy"] * 100
        low, high = [
            item * 100 for item in metrics[model_id]["balanced_accuracy_ci_95"]
        ]
        x, y = point(size, score)
        _, y_low = point(size, low)
        _, y_high = point(size, high)
        draw.line((x, y_high, x, y_low), fill=blue, width=3)
        draw.line((x - 8, y_high, x + 8, y_high), fill=blue, width=3)
        draw.line((x - 8, y_low, x + 8, y_low), fill=blue, width=3)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=blue)
        hardware_points.append((x, y))
    for first, second in zip(hardware_points, hardware_points[1:]):
        draw.line((*first, *second), fill=blue, width=3)

    draw.text(
        (left + 300, height - 58),
        "Number of qubits",
        fill="black",
        font=label,
    )
    draw.text((left, height - 105), "Balanced accuracy (%)", fill="black", font=label)
    draw.line((left + 500, height - 90, left + 540, height - 90), fill=blue, width=3)
    draw.ellipse(
        (left + 514, height - 97, left + 528, height - 83), fill=blue
    )
    draw.text(
        (left + 550, height - 102),
        "IBM Marrakesh; measured points with 95% stratified-bootstrap CI",
        fill="black",
        font=small,
    )
    draw.text(
        (left + 550, height - 77),
        f"Dashed line: nominal chance ({100 * CHANCE:.2f}%)",
        fill=gray,
        font=small,
    )
    image.save(path, format="PNG")


def analyze() -> Path:
    paths = [OUTPUT_ROOT / name for name in NEW_OUTPUTS]
    if any(path.exists() for path in paths):
        raise FileExistsError("Final extension analysis already exists; refusing overwrite")

    model_manifest = json.loads(
        (OUTPUT_ROOT / "QNIM_SCALING_MODEL_MANIFEST.json").read_text(encoding="utf-8")
    )
    prep_integrity_path = OUTPUT_ROOT / "QNIM_SCALING_INTEGRITY.json"
    prep_integrity = json.loads(prep_integrity_path.read_text(encoding="utf-8"))
    if (
        prep_integrity.get("jobs_submitted") is not False
        or prep_integrity.get("sampler_initialized") is not False
        or prep_integrity.get("test_accessed") is not False
        or model_manifest.get("test_accessed") is not False
    ):
        raise ValueError("Preparation integrity is not submission-pristine")
    _verify_preparation_files(prep_integrity)

    X_validation, y_validation, _, dataset_manifest, _ = (
        physical._load_dataset_and_models()
    )
    del X_validation
    if (
        dataset_manifest["dataset_id"] != model_manifest["dataset_id"]
        or model_manifest["dataset_id"] != "QNIM_Q1_6_DATASET_V2_PCA64"
    ):
        raise ValueError("Extension and current immutable dataset do not match")
    selection = model_manifest["validation_selection"]
    selected_rows = [int(row) for row in selection["rows"]]
    labels = y_validation[selected_rows]
    labels_by_row = {
        row: int(y_validation[row]) for row in selected_rows
    }
    if (
        len(selected_rows) != 260
        or selected_rows != sorted(set(selected_rows))
        or not np.array_equal(
            np.bincount(labels, minlength=N_CLASSES), np.full(N_CLASSES, 20)
        )
    ):
        raise ValueError("Frozen validation selection is invalid")

    previous_manifest = json.loads(
        (PREVIOUS_DIR / "QNIM_SCALING_MODEL_MANIFEST.json").read_text(encoding="utf-8")
    )
    previous_q16_route = next(
        model["physical_layout"]
        for model in previous_manifest["models"]
        if model["model_id"] == "Q16_50"
    )
    if len(previous_q16_route) != 16 or len(set(previous_q16_route)) != 16:
        raise ValueError("Archived Q16 physical layout is invalid")
    previous_integrity = json.loads(
        (PREVIOUS_DIR / "QNIM_SCALING_INTEGRITY.json").read_text(encoding="utf-8")
    )
    _audit_previous_campaign(
        previous_manifest, previous_integrity, selected_rows, y_validation
    )
    old_results, result_fields = _read_csv(PREVIOUS_DIR / "QNIM_SCALING_RESULTS.csv")
    old_predictions, prediction_fields = _read_csv(
        PREVIOUS_DIR / "QNIM_SCALING_PREDICTIONS.csv"
    )
    old_confusions, confusion_fields = _read_csv(
        PREVIOUS_DIR / "QNIM_SCALING_CONFUSION_MATRICES.csv"
    )
    previous_stats = json.loads(
        (PREVIOUS_DIR / "QNIM_SCALING_STATISTICS.json").read_text(encoding="utf-8")
    )
    previous_metrics_by_id = {row["model_id"]: row for row in old_results}
    if set(previous_metrics_by_id) != {f"Q{n}_50" for n in range(8, 17)}:
        raise ValueError("Previous campaign does not contain the full Q8-Q16 curve")

    previous_prediction_map = {
        (row["model_id"], int(row["validation_row"])): row
        for row in old_predictions
    }
    physical_predictions: dict[str, np.ndarray] = {}
    physical_probabilities: dict[str, np.ndarray] = {}
    physical_metrics: dict[str, dict[str, Any]] = {}
    for model_id in OLD_MEASURED_MODELS:
        sources = [previous_prediction_map[(model_id, row)] for row in selected_rows]
        if any(
            source["physical_status"] != "RESULTS_AVAILABLE"
            or int(source["true_label"]) != labels_by_row[int(source["validation_row"])]
            for source in sources
        ):
            raise ValueError(f"{model_id} archived hardware predictions are incomplete")
        probabilities = np.asarray(
            [
                [
                    float(source[f"physical_probability_class_{class_id:02d}"])
                    for class_id in range(N_CLASSES)
                ]
                for source in sources
            ],
            dtype=np.float64,
        )
        predictions = probabilities.argmax(axis=1)
        if any(
            int(source["physical_predicted_label"]) != int(prediction)
            for source, prediction in zip(sources, predictions)
        ):
            raise ValueError(f"{model_id} archived predictions do not match probabilities")
        physical_probabilities[model_id] = probabilities
        physical_predictions[model_id] = predictions

    new_models = {item["model_id"]: item for item in model_manifest["models"]}
    if set(new_models) != set(PREPARED_MODELS):
        raise ValueError("New extension manifest does not contain all prepared sizes")
    states: dict[str, dict[str, np.ndarray]] = {}
    for model_id in PREPARED_MODELS:
        model = new_models[model_id]
        model_dir = OUTPUT_ROOT / "checkpoints" / model_id
        state_path = model_dir / "model_state.npz"
        checkpoint_manifest_path = model_dir / "checkpoint_manifest.json"
        checkpoint = json.loads(checkpoint_manifest_path.read_text(encoding="utf-8"))
        if (
            integer._sha256(state_path) != model["checkpoint_sha256"]
            or integer._sha256(checkpoint_manifest_path)
            != model["checkpoint_manifest_sha256"]
            or checkpoint.get("checkpoint_sha256") != model["checkpoint_sha256"]
            or checkpoint.get("test_accessed") is not False
        ):
            raise ValueError(f"{model_id} frozen checkpoint integrity failed")
        with np.load(state_path, allow_pickle=False) as archive:
            state = {key: np.array(archive[key]) for key in archive.files}
        if model["component_sha256"] != {
            key: _array_sha256(value) for key, value in state.items()
        }:
            raise ValueError(f"{model_id} checkpoint component hash mismatch")
        states[model_id] = state

    aer_by_model_row, _ = _load_new_aer(selected_rows, labels_by_row)
    run_dir, events, job_records = _load_run()
    accepted_jobs = {
        event["model_id"]: event["job_id"]
        for event in events
        if event.get("event") == "JOB_ACCEPTED"
        and event.get("model_id") in PREPARED_MODELS
        and event.get("job_id")
    }
    accepted_events = [
        event
        for event in events
        if event.get("event") == "JOB_ACCEPTED"
        and event.get("model_id") in PREPARED_MODELS
    ]
    prepared_selected = tuple(
        json.loads(
            (OUTPUT_ROOT / "QNIM_SCALING_PREFLIGHT.json").read_text(
                encoding="utf-8"
            )
        )["budget_estimates"]["selected_plan"]["models"]
    )
    if (
        len(accepted_events) != len(accepted_jobs)
        or len(accepted_jobs) > len(PREPARED_MODELS)
        or not set(accepted_jobs).issubset(set(prepared_selected))
    ):
        raise ValueError("Execution ledger contains duplicate or unauthorized job IDs")
    failed_models = {
        event.get("model_id")
        for event in events
        if event.get("event")
        in (
            "SUBMISSION_UNKNOWN",
            "JOB_ID_UNAVAILABLE",
            "RESULT_COLLECTION_FAILED",
            "RESULT_VALIDATION_FAILED",
        )
    }
    counts_by_model = {}
    raw_integrity = {}
    job_ids = {}
    statuses = {}
    for model_id in PREPARED_MODELS:
        record = job_records.get(model_id)
        if record and record.get("final_status") in ("JobStatus.DONE", "DONE"):
            if run_dir is None or accepted_jobs.get(model_id) != record.get("job_id"):
                raise ValueError(f"{model_id} job record has no matching acceptance event")
            counts, integrity = _load_new_counts(
                run_dir,
                model_id,
                new_models[model_id],
                record,
                selected_rows,
                labels_by_row,
            )
            counts_by_model[model_id] = counts
            raw_integrity[model_id] = integrity
            job_ids[model_id] = record["job_id"]
            statuses[model_id] = "RESULTS_AVAILABLE"
            n_qubits = int(new_models[model_id]["qubits"])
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
            if features.shape != (260, 6 * n_qubits - 3):
                raise ValueError(f"{model_id} reconstructed feature shape mismatch")
            probabilities = _head_probabilities(
                features,
                tuple(states[model_id][key] for key in ("W1", "b1", "W2", "b2")),
            )
            if not np.isfinite(probabilities).all() or not np.allclose(
                probabilities.sum(axis=1), 1.0
            ):
                raise ValueError(f"{model_id} physical probabilities are invalid")
            physical_probabilities[model_id] = probabilities
            physical_predictions[model_id] = probabilities.argmax(axis=1)
        elif record:
            job_ids[model_id] = str(record.get("job_id") or "")
            statuses[model_id] = f"FAILED_{record.get('final_status', 'UNKNOWN')}"
        elif model_id in accepted_jobs:
            job_ids[model_id] = accepted_jobs[model_id]
            statuses[model_id] = "SUBMITTED_RESULT_UNAVAILABLE"
        elif model_id in failed_models:
            statuses[model_id] = "SUBMISSION_OR_RESULT_FAILURE"
        elif model_id in prepared_selected:
            statuses[model_id] = (
                "NOT_EXECUTED_AFTER_PRIOR_FAILURE"
                if run_dir is not None
                else "NOT_EXECUTED_EXECUTION_NOT_STARTED"
            )
        else:
            statuses[model_id] = "NOT_EXECUTED_BUDGET_LIMIT"

    measured_models = sorted(
        physical_predictions,
        key=lambda model_id: int(model_id[1:].split("_")[0]),
    )
    if not measured_models:
        raise RuntimeError("No complete hardware results are available to analyze")
    bootstrap_indices = previous_analysis._bootstrap_indices(
        labels, BOOTSTRAP_REPLICATES, ANALYSIS_SEED
    )
    bootstrap_metrics = {
        model_id: previous_analysis._bootstrap_metrics(
            labels, physical_predictions[model_id], bootstrap_indices
        )
        for model_id in measured_models
    }
    for model_id in measured_models:
        predictions = physical_predictions[model_id]
        probabilities = physical_probabilities[model_id]
        _, metrics = _calculated_metrics(labels, probabilities)
        metrics["balanced_accuracy_ci_95"] = [
            float(np.quantile(bootstrap_metrics[model_id][0], 0.025)),
            float(np.quantile(bootstrap_metrics[model_id][0], 0.975)),
        ]
        physical_metrics[model_id] = metrics

    chance_tests = []
    for index, model_id in enumerate(measured_models):
        test = previous_analysis._permutation_vs_chance(
            labels, physical_predictions[model_id], ANALYSIS_SEED + 100 + index
        )
        test["model_id"] = model_id
        chance_tests.append(test)
    previous_analysis._holm_adjust(chance_tests, "p_value_one_sided")
    chance_by_model = {item["model_id"]: item for item in chance_tests}

    pairwise = []
    bootstrap_rows = []
    for model_id in measured_models:
        balanced, accuracy = bootstrap_metrics[model_id]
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
                    "seed": ANALYSIS_SEED,
                }
            )
    comparison_index = 0
    for left_index, model_a in enumerate(measured_models):
        for model_b in measured_models[left_index + 1 :]:
            delta = bootstrap_metrics[model_b][0] - bootstrap_metrics[model_a][0]
            permutation = physical_analysis._paired_swap_permutation(
                labels,
                physical_predictions[model_a],
                physical_predictions[model_b],
                ANALYSIS_SEED + 500 + comparison_index,
            )
            pairwise.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "delta_balanced_accuracy_b_minus_a": float(
                        physical_metrics[model_b]["balanced_accuracy"]
                        - physical_metrics[model_a]["balanced_accuracy"]
                    ),
                    "bootstrap_ci_95": [
                        float(np.quantile(delta, 0.025)),
                        float(np.quantile(delta, 0.975)),
                    ],
                    "bootstrap_std": float(delta.std(ddof=1)),
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": ANALYSIS_SEED,
                    "permutation": permutation,
                }
            )
            for replicate, estimate in enumerate(delta):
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
                        "seed": ANALYSIS_SEED,
                    }
                )
            comparison_index += 1
    physical_analysis._holm_adjust(pairwise)

    qubit_counts = np.asarray(
        [int(model_id[1:].split("_")[0]) for model_id in measured_models],
        dtype=np.float64,
    )
    centered_qubits = qubit_counts - qubit_counts.mean()
    slope_denominator = float(np.sum(centered_qubits**2))
    observed_ba = np.asarray(
        [physical_metrics[model_id]["balanced_accuracy"] for model_id in measured_models]
    )
    slope = float(np.sum(centered_qubits * observed_ba) / slope_denominator)
    bootstrap_ba = np.stack(
        [bootstrap_metrics[model_id][0] for model_id in measured_models], axis=1
    )
    slope_distribution = (bootstrap_ba @ centered_qubits) / slope_denominator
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
                "seed": ANALYSIS_SEED,
            }
        )

    new_shot_summaries = {}
    for index, model_id in enumerate(PREPARED_MODELS):
        if model_id not in counts_by_model:
            continue
        summary, distribution = physical_analysis._shot_bootstrap(
            model_id,
            int(new_models[model_id]["qubits"]),
            selected_rows,
            counts_by_model[model_id],
            states[model_id],
            labels,
            ANALYSIS_SEED + 2_000 + index,
        )
        new_shot_summaries[model_id] = summary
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
                    "seed": summary["seed"],
                }
            )

    aer_metrics_new = {}
    aer_probabilities_new = {}
    aer_predictions_new = {}
    for model_id in PREPARED_MODELS:
        probs = np.stack(
            [aer_by_model_row[model_id][row] for row in selected_rows]
        )
        predictions, metrics = _calculated_metrics(labels, probs)
        aer_probabilities_new[model_id] = probs
        aer_predictions_new[model_id] = predictions
        aer_metrics_new[model_id] = metrics

    new_prediction_rows = []
    new_result_rows = []
    new_confusion_rows = []
    statistics_models: dict[str, Any] = {}
    for model_id in MODEL_IDS[:9]:
        old_model = previous_metrics_by_id[model_id]
        stats_model = previous_stats.get("models", {}).get(model_id, {})
        statistics_models[model_id] = {
            **stats_model,
            "physical_status": old_model["physical_status"],
            "physical_job_id": old_model["physical_job_id"] or None,
            "hardware_metrics": (
                {
                    **physical_metrics[model_id],
                    "balanced_accuracy_ci_95": [
                        float(np.quantile(bootstrap_metrics[model_id][0], 0.025)),
                        float(np.quantile(bootstrap_metrics[model_id][0], 0.975)),
                    ],
                    "accuracy_ci_95": [
                        float(np.quantile(bootstrap_metrics[model_id][1], 0.025)),
                        float(np.quantile(bootstrap_metrics[model_id][1], 0.975)),
                    ],
                    "difference_from_nominal_chance": (
                        physical_metrics[model_id]["balanced_accuracy"] - CHANCE
                    ),
                    "permutation_vs_chance": chance_by_model[model_id],
                }
                if model_id in physical_metrics
                else None
            ),
        }

    calibration = json.loads(
        (OUTPUT_ROOT / "calibration" / "QNIM_SCALING_CALIBRATION.json").read_text(
            encoding="utf-8"
        )
    )
    calibration_by_size = calibration.get("layouts_by_model", {})
    job_usage_records = []
    for model_id in PREPARED_MODELS:
        model = new_models[model_id]
        n_qubits = int(model["qubits"])
        aer_probs = aer_probabilities_new[model_id]
        aer_preds = aer_predictions_new[model_id]
        status = statuses[model_id]
        is_measured = model_id in physical_metrics
        physical_probs = physical_probabilities.get(model_id)
        physical_preds = physical_predictions.get(model_id)
        record_rows = _new_prediction_rows(
            model_id,
            n_qubits,
            selected_rows,
            labels_by_row,
            aer_probs,
            physical_probs,
            job_ids.get(model_id),
            status,
        )
        new_prediction_rows.extend(record_rows)
        _append_confusions(
            new_confusion_rows,
            model_id,
            n_qubits,
            labels,
            aer_preds,
            "Aer/MPS",
        )
        if is_measured:
            _append_confusions(
                new_confusion_rows,
                model_id,
                n_qubits,
                labels,
                physical_preds,
                "IBM Marrakesh",
            )

        info = model["circuit_info"]
        pubs = model["compiled_pubs"]
        depths = [int(pub["depth"]) for pub in pubs]
        two_qubit = [int(pub["two_qubit_gate_count"]) for pub in pubs]
        hardware_metrics = physical_metrics.get(model_id)
        hardware_ci = (
            [
                float(np.quantile(bootstrap_metrics[model_id][0], 0.025)),
                float(np.quantile(bootstrap_metrics[model_id][0], 0.975)),
            ]
            if is_measured
            else None
        )
        accuracy_ci = (
            [
                float(np.quantile(bootstrap_metrics[model_id][1], 0.025)),
                float(np.quantile(bootstrap_metrics[model_id][1], 0.975)),
            ]
            if is_measured
            else None
        )
        aer_metrics = aer_metrics_new[model_id]
        result_row = {
            "model_id": model_id,
            "qubits": n_qubits,
            "pca_components": n_qubits,
            "total_trainable_parameters": model["total_trainable_parameters"],
            "readout_features": model["readout_feature_count"],
            "readout_hidden_size": model["readout_hidden_size"],
            "logical_depth": info["state_preparation_depth"],
            "max_compiled_depth": max(depths) if depths else "",
            "mean_two_qubit_gates_per_circuit": (
                float(np.mean(two_qubit)) if two_qubit else ""
            ),
            "max_two_qubit_gates_per_circuit": max(two_qubit) if two_qubit else "",
            "entanglement": model["ansatz"],
            "seed": 42,
            "spsa_steps": 50,
            "quantum_parameters": int(info["n_quantum_parameters"]),
            "checkpoint_sha256": model["checkpoint_sha256"],
            "physical_status": status,
            "physical_job_id": job_ids.get(model_id, ""),
            "physical_pubs": physical.PUBS_PER_MODEL if is_measured else 0,
            "physical_shots": (
                physical.PUBS_PER_MODEL * physical.SHOTS if is_measured else 0
            ),
            "physical_accuracy": (
                hardware_metrics["accuracy"] if is_measured else ""
            ),
            "physical_balanced_accuracy": (
                hardware_metrics["balanced_accuracy"] if is_measured else ""
            ),
            "physical_balanced_accuracy_ci95_low": (
                hardware_ci[0] if hardware_ci else ""
            ),
            "physical_balanced_accuracy_ci95_high": (
                hardware_ci[1] if hardware_ci else ""
            ),
            "physical_macro_precision": (
                hardware_metrics["macro_precision"] if is_measured else ""
            ),
            "physical_macro_recall": (
                hardware_metrics["macro_recall"] if is_measured else ""
            ),
            "physical_macro_f1": hardware_metrics["macro_f1"] if is_measured else "",
            "physical_delta_vs_chance": (
                hardware_metrics["balanced_accuracy"] - CHANCE
                if is_measured
                else ""
            ),
            "chance_permutation_p_holm": (
                chance_by_model[model_id]["holm_adjusted_p_value"]
                if is_measured
                else ""
            ),
            "aer_mps_accuracy": aer_metrics["accuracy"],
            "aer_mps_balanced_accuracy": aer_metrics["balanced_accuracy"],
            "aer_mps_macro_f1": aer_metrics["macro_f1"],
        }
        new_result_rows.append(result_row)
        layout_summary = calibration_by_size.get(f"Q{n_qubits}", {})
        job_record = job_records.get(model_id, {})
        job_calibration_path = (
            run_dir / "calibration" / f"{model_id}_CALIBRATION.json"
            if run_dir is not None
            else None
        )
        statistics_models[model_id] = {
            "qubits": n_qubits,
            "pca_components": n_qubits,
            "total_trainable_parameters": model["total_trainable_parameters"],
            "quantum_parameters": int(info["n_quantum_parameters"]),
            "readout_features": model["readout_feature_count"],
            "readout_hidden_size": model["readout_hidden_size"],
            "readout_parameters": model["readout_parameters"],
            "checkpoint_sha256": model["checkpoint_sha256"],
            "checkpoint_manifest_sha256": model["checkpoint_manifest_sha256"],
            "training": {
                "seed": 42,
                "spsa_steps": 50,
                "optimizer": model["optimizer"],
                "loss": model["loss"],
                "readout_classifier": "one-hidden-layer MLP; 13-class softmax",
            },
            "physical_status": status,
            "physical_job_id": job_ids.get(model_id),
            "compiled_circuit_complexity": {
                "logical_depth": info["state_preparation_depth"],
                "max_depth": max(depths) if depths else None,
                "mean_depth": float(np.mean(depths)) if depths else None,
                "mean_two_qubit_gates_per_circuit": (
                    float(np.mean(two_qubit)) if two_qubit else None
                ),
                "max_two_qubit_gates_per_circuit": max(two_qubit) if two_qubit else None,
                "entanglement": model["ansatz"],
                "layout": model["physical_layout"],
            },
            "aer_mps_metrics": aer_metrics,
            "hardware_metrics": (
                {
                    **hardware_metrics,
                    "balanced_accuracy_ci_95": hardware_ci,
                    "accuracy_ci_95": accuracy_ci,
                    "difference_from_nominal_chance": (
                        hardware_metrics["balanced_accuracy"] - CHANCE
                    ),
                    "permutation_vs_chance": chance_by_model[model_id],
                    "finite_shot_uncertainty": new_shot_summaries.get(model_id),
                    "raw_count_integrity": raw_integrity.get(model_id),
                    "layout": model["physical_layout"],
                    "calibration": layout_summary,
                    "calibration_snapshot_sha256": (
                        integer._sha256(job_calibration_path)
                        if job_calibration_path is not None
                        and job_calibration_path.is_file()
                        else None
                    ),
                    "runtime_usage": job_record,
                }
                if is_measured
                else None
            ),
        }
        if job_record:
            job_usage_records.append(
                {
                    "model_id": model_id,
                    "job_id": job_record.get("job_id"),
                    "status": job_record.get("final_status"),
                    "pubs": job_record.get("pubs_received"),
                    "shots": job_record.get("shots_received_total"),
                    "job_usage_seconds": job_record.get("job_usage_seconds"),
                    "runtime_metrics_usage": job_record.get("job_metrics_usage"),
                    "account_seconds_delta": job_record.get(
                        "account_seconds_delta_during_job"
                    ),
                    "account_ru_delta": job_record.get(
                        "account_ru_delta_during_job"
                    ),
                    "reported_actual_seconds_for_budget": job_record.get(
                        "reported_actual_seconds_for_budget"
                    ),
                    "conservative_ru_for_budget": job_record.get(
                        "conservative_ru_for_budget"
                    ),
                    "quota_after": job_record.get("quota_after"),
                }
            )

    updated_results = old_results + new_result_rows
    updated_predictions = old_predictions + new_prediction_rows
    updated_confusions = old_confusions + new_confusion_rows
    measured_sizes = [
        int(model_id[1:].split("_")[0]) for model_id in measured_models
    ]
    slope_direction = (
        "positive linear trend supported by the paired-bootstrap interval"
        if slope_ci[0] > 0
        else (
            "negative linear trend supported by the paired-bootstrap interval"
            if slope_ci[1] < 0
            else "no statistically supported linear trend; the interval includes zero"
        )
    )
    scaling_trend = {
        "measured_model_ids": measured_models,
        "measured_qubits": measured_sizes,
        "balanced_accuracy": [
            physical_metrics[model_id]["balanced_accuracy"]
            for model_id in measured_models
        ],
        "slope_per_qubit": slope,
        "slope_ci95_paired_stratified_bootstrap": slope_ci,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": ANALYSIS_SEED,
        "interpretation": slope_direction,
    }

    resource_path = OUTPUT_ROOT / "QNIM_SCALING_RESOURCE_USAGE.json"
    initial_resources = json.loads(resource_path.read_text(encoding="utf-8"))
    completed_usage = [
        entry["reported_actual_seconds_for_budget"]
        for entry in job_usage_records
        if entry["reported_actual_seconds_for_budget"] is not None
    ]
    resource_usage = {
        **initial_resources,
        "execution_run_id": run_dir.name if run_dir else None,
        "jobs": job_usage_records,
        "completed_jobs": len(job_usage_records),
        "total_reported_actual_seconds": (
            float(sum(completed_usage))
            if len(completed_usage) == len(job_usage_records)
            else None
        ),
        "total_account_seconds_delta": (
            float(
                sum(
                    entry["account_seconds_delta"]
                    for entry in job_usage_records
                    if entry["account_seconds_delta"] is not None
                )
            )
            if all(
                entry["account_seconds_delta"] is not None
                for entry in job_usage_records
            )
            else None
        ),
        "total_account_ru_delta": (
            float(
                sum(
                    entry["account_ru_delta"]
                    for entry in job_usage_records
                    if entry["account_ru_delta"] is not None
                )
            )
            if all(
                entry["account_ru_delta"] is not None
                for entry in job_usage_records
            )
            else None
        ),
        "final_quota_snapshot": (
            job_usage_records[-1]["quota_after"] if job_usage_records else None
        ),
        "test_accessed": False,
    }

    stats = {
        "analysis_status": "combined exploratory Q8-Q32; hardware-only scaling inference",
        "backend": physical.BACKEND_NAME,
        "instance": physical.INSTANCE_NAME,
        "dataset_id": model_manifest["dataset_id"],
        "dataset_manifest_sha256": model_manifest["dataset_manifest_sha256"],
        "validation_examples": 260,
        "examples_per_class": 20,
        "nominal_chance": CHANCE,
        "execution_run_id": run_dir.name if run_dir else None,
        "job_ids": job_ids,
        "models": statistics_models,
        "measured_hardware_models": measured_models,
        "unmeasured_extension_models": {
            model_id: statuses[model_id]
            for model_id in PREPARED_MODELS
            if model_id not in physical_metrics
        },
        "permutation_tests_vs_chance": chance_tests,
        "pairwise_hardware_comparisons": pairwise,
        "scaling_trend": scaling_trend,
        "layout_comparison": model_manifest["layout_search_comparison"],
        "statistical_caveats": [
            "The 260 validation examples were reused from earlier exploratory work; this is not independent confirmatory validation.",
            "TEST was not accessed.",
            "Only one training seed (42) was used; variability between training runs is unquantified.",
            "This is a system-scaling curve: PCA dimensions, quantum parameters, readout feature counts, and classifier capacity change with register size.",
            "The previous Q8-Q16 physical route could not extend to Q18; the Q18-Q32 layout was selected separately using current calibration, confounding qubit count with physical layout.",
            "The fitted slope summarizes measured sizes only and does not establish a causal effect of qubit count.",
        ],
        "circuit_validation_caveats": [
            "Exact full-statevector equivalence is checked only on the first three PUBs for models up to 20 qubits; it is exponential in register size.",
            "Larger circuits use target-supported ISA instructions, preserved physical layout, measurement mapping, and QPY round-trip/hash checks.",
        ],
        "causal_control_design_not_executed": [
            "Run a preregistered factorial control with fixed PCA dimension, fixed readout feature mask/width, and fixed classical-head parameter count across register sizes.",
            "Add parameter-matched controls by tying or freezing surplus per-qubit rotations, alongside the native unmodified QNIM scaling arm.",
            "Repeat each configuration across multiple training seeds while keeping train/validation identifiers and shots fixed.",
            "Randomize or counterbalance hardware job order and compare nested layouts on the same calibration window; report layout as a blocking factor.",
            "Select all configurations using TRAIN only and reserve an untouched test set for a separately authorized confirmatory study.",
        ],
        "test_accessed": False,
    }

    for row in updated_results:
        if row.get("physical_status") == "RESULTS_AVAILABLE":
            model_id = row["model_id"]
            if model_id in physical_metrics:
                metric = physical_metrics[model_id]
                row["physical_accuracy"] = metric["accuracy"]
                row["physical_balanced_accuracy"] = metric["balanced_accuracy"]
                row["physical_balanced_accuracy_ci95_low"] = float(
                    np.quantile(bootstrap_metrics[model_id][0], 0.025)
                )
                row["physical_balanced_accuracy_ci95_high"] = float(
                    np.quantile(bootstrap_metrics[model_id][0], 0.975)
                )
                row["physical_macro_precision"] = metric["macro_precision"]
                row["physical_macro_recall"] = metric["macro_recall"]
                row["physical_macro_f1"] = metric["macro_f1"]
                row["physical_delta_vs_chance"] = metric["balanced_accuracy"] - CHANCE
                row["chance_permutation_p_holm"] = chance_by_model[model_id][
                    "holm_adjusted_p_value"
                ]

    report_lines = [
        "# Informe de extensión QNIM Q18-Q32 en IBM Quantum",
        "",
        f"- Generado (UTC): {datetime.now(timezone.utc).isoformat()}",
        "- Backend físico: IBM Marrakesh (`ibm_marrakesh`), instancia `open-instance`.",
        f"- Dataset: `{model_manifest['dataset_id']}`; 260 ejemplos VALIDATION equilibrados, 20 por clase.",
        "- Protocolo: 3 bases Z/X/Y, 128 shots/PUB, 780 PUBs (99.840 shots) por modelo medido.",
        "- TEST: no accedido. Pesos congelados antes de medir.",
        f"- Modelos físicamente medidos en esta extensión: {', '.join(model_id for model_id in PREPARED_MODELS if model_id in physical_metrics) or 'ninguno'}.",
        f"- Modelos no medidos: {', '.join(f'{model_id} ({statuses[model_id]})' for model_id in PREPARED_MODELS if model_id not in physical_metrics) or 'ninguno'}.",
        "",
        "## Curva física Q8-Q32",
        "",
        "| Qubits | Estado físico | Job IBM | PUBs | Shots | Balanced accuracy (IC 95%) |",
        "|---:|---|---|---:|---:|---:|",
    ]
    all_result_by_id = {row["model_id"]: row for row in updated_results}
    for model_id in MODEL_IDS:
        row = all_result_by_id[model_id]
        qubits = int(row["qubits"])
        score = row["physical_balanced_accuracy"]
        if score in ("", None):
            ba_text = "No medido"
        else:
            ci_low = float(row["physical_balanced_accuracy_ci95_low"])
            ci_high = float(row["physical_balanced_accuracy_ci95_high"])
            ba_text = f"{100 * float(score):.2f}% [{100 * ci_low:.2f}, {100 * ci_high:.2f}]"
        report_lines.append(
            f"| {qubits} | {row['physical_status']} | {row['physical_job_id'] or '—'} "
            f"| {row['physical_pubs']} | {row['physical_shots']} | {ba_text} |"
        )

    report_lines.extend(
        [
            "",
            "Los puntos Q8/Q10/Q12/Q14/Q16 se recuperan sin modificarlos de la campaña anterior; su manifiesto e integridad se revalidaron antes de preparar esta extensión. Q9/Q11/Q13/Q15 no tienen resultados IBM.",
            "",
            "## Trabajos y consumo",
            "",
            "| Modelo | Job ID | Estado | Segundos Runtime reportados | Delta RU de cuenta |",
            "|---|---|---|---:|---:|",
        ]
    )
    usage_by_model = {entry["model_id"]: entry for entry in job_usage_records}
    for model_id in PREPARED_MODELS:
        usage = usage_by_model.get(model_id, {})
        report_lines.append(
            f"| {model_id} | {usage.get('job_id', job_ids.get(model_id, '—')) or '—'} "
            f"| {usage.get('status', statuses[model_id])} "
            f"| {usage.get('reported_actual_seconds_for_budget', '—')} "
            f"| {usage.get('account_ru_delta', '—')} |"
        )
    report_lines.extend(
        [
            "",
            f"Cuota inicial consultada: {initial_resources.get('available_seconds')} segundos y {initial_resources.get('available_ru')} RU. El plan presupuestado fue {initial_resources.get('selected_plan', {}).get('models', [])}; el RU por minuto es solo equivalencia aproximada. El estado final y los deltas reportados están en `QNIM_SCALING_RESOURCE_USAGE.json`.",
            "",
            "## Layout y calibración",
            "",
            f"- Ruta Q16 histórica: `{previous_q16_route}`.",
            f"- Decisión: `{model_manifest['layout_search_comparison']['selected_search']}`.",
            f"- Comparación de score de calibración: prefijo histórico extendible {model_manifest['layout_search_comparison'].get('previous_prefix_best_score')}; búsqueda global {model_manifest['layout_search_comparison'].get('global_best_score')}. Es una función proxy de calibración, no una fidelidad predicha.",
            "- El extremo del layout histórico no permitió extender Q16; la ruta física elegida para tamaños mayores se registra por modelo en el manifiesto y en cada snapshot de calibración.",
            "- Las métricas por qubit/enlace y los snapshots de preparación/ejecución se conservan en `calibration/` y `executions/<run>/calibration/`.",
            "",
            "## Estadística",
            "",
            f"- Chance nominal: {100 * CHANCE:.2f}%. Pruebas de permutación por modelo con corrección Holm: "
            + ", ".join(
                f"{item['model_id']} p-ajustada={item['holm_adjusted_p_value']:.4g}"
                for item in chance_tests
            )
            + ".",
            f"- Pendiente pareada de balanced accuracy frente a qubits: {100 * slope:.3f} puntos porcentuales/qubit; IC 95% bootstrap [{100 * slope_ci[0]:.3f}, {100 * slope_ci[1]:.3f}].",
            f"- Conclusión de tendencia: {slope_direction}.",
            f"- Se calcularon {len(pairwise)} comparaciones pareadas; p-values con corrección Holm y diferencias con bootstrap estratificado están en `QNIM_SCALING_STATISTICS.json` y `QNIM_SCALING_BOOTSTRAP_RESULTS.csv`.",
            "",
            "## Interpretación y controles causales",
            "",
            "Esta curva describe el escalado del sistema QNIM completo, no el efecto aislado de añadir qubits: cambian dimensiones PCA, parámetros cuánticos, features de lectura y capacidad del MLP. Además, la ruta física para Q18-Q32 difiere de la ruta histórica Q8-Q16.",
            "",
            "No se ejecutaron controles causales adicionales. El diseño propuesto (separado de esta curva) es: (1) brazo nativo de escalado; (2) brazo con dimensión PCA, máscara/ancho de lectura y parámetros del head igualados; (3) control con parámetros cuánticos sobrantes atados/congelados; (4) múltiples semillas; (5) orden de jobs contrabalanceado en la misma ventana de calibración; (6) TRAIN-only para selección y TEST reservado para un estudio confirmatorio separado.",
            "",
            "## Limitaciones",
            "",
            "- Validación exploratoria reutilizada; no es evidencia confirmatoria independiente.",
            "- Una sola semilla de entrenamiento (42); no se estimó la variabilidad entre entrenamientos.",
            "- El bootstrap cuantifica variación de ejemplos dentro de esta selección y, para los nuevos jobs, la incertidumbre finita de shots; no sustituye semillas nuevas ni replicación independiente.",
            "- La equivalencia por statevector completo es exponencial: se limita a los tres primeros PUBs de modelos de hasta 20 qubits; Q24/Q32 usan comprobaciones estructurales de ISA, layout, mapa de medidas y QPY.",
            "- Las configuraciones que excedieron el margen presupuestario no se midieron. No se redujeron ejemplos ni shots.",
            "- No se afirma causalidad ni mejora estadísticamente significativa sin respaldo de las pruebas.",
            "",
            "## Integridad",
            "",
            f"- Checksums SHA-256 finales: {len(prep_integrity.get('files_sha256', {}))} artefactos de preparación verificados, más todos los artefactos de ejecución y análisis.",
            "- Conteos crudos conservados en `executions/<run>/raw_counts/`; ledger de envíos por job en `executions/<run>/SUBMISSION_LEDGER.jsonl`.",
            "- El manifiesto de integridad final excluye únicamente su propio hash y referencia la campaña Q8-Q16 previa.",
        ]
    )

    _write_csv_new(
        OUTPUT_ROOT / NEW_OUTPUTS[1], updated_results, result_fields
    )
    _write_csv_new(
        OUTPUT_ROOT / NEW_OUTPUTS[2], updated_predictions, prediction_fields
    )
    _write_csv_new(
        OUTPUT_ROOT / NEW_OUTPUTS[3],
        updated_confusions,
        confusion_fields,
    )
    _write_csv_new(
        OUTPUT_ROOT / NEW_OUTPUTS[5],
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
    (OUTPUT_ROOT / NEW_OUTPUTS[0]).write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8", newline="\n"
    )
    _write_hardware_plot(
        OUTPUT_ROOT / NEW_OUTPUTS[6],
        measured_sizes,
        physical_metrics,
    )
    stats["physical_raw_count_integrity"] = raw_integrity
    stats["calibration_snapshot_sha256"] = integer._sha256(
        OUTPUT_ROOT / "calibration" / "QNIM_SCALING_CALIBRATION.json"
    )
    stats["test_accessed"] = False
    _write_json_replace(OUTPUT_ROOT / "QNIM_SCALING_STATISTICS.json", stats)
    _write_json_replace(resource_path, resource_usage)
    _append_ledger(
        OUTPUT_ROOT / "QNIM_SCALING_JOB_LEDGER.jsonl",
        {
            "event": "ANALYSIS_COMPLETE",
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "execution_run_id": run_dir.name if run_dir else None,
            "measured_models": measured_models,
            "job_ids": job_ids,
            "test_accessed": False,
        },
    )

    final_files = {}
    for path in sorted(OUTPUT_ROOT.rglob("*")):
        if path.is_file() and path.name != "QNIM_SCALING_INTEGRITY.json":
            relative = str(path.relative_to(OUTPUT_ROOT)).replace("\\", "/")
            final_files[relative] = integer._sha256(path)
    final_integrity = {
        "campaign_id": "QNIM_Q18_Q32_PHYSICAL_EXTENSION",
        "previous_campaign_integrity_sha256": integer._sha256(
            PREVIOUS_DIR / "QNIM_SCALING_INTEGRITY.json"
        ),
        "files_sha256": final_files,
        "file_count": len(final_files),
        "execution_run_id": run_dir.name if run_dir else None,
        "job_ids": job_ids,
        "measured_models": measured_models,
        "pubs_verified": {
            model_id: raw_integrity[model_id]["pubs_verified"]
            for model_id in raw_integrity
        },
        "shots_verified": {
            model_id: raw_integrity[model_id]["shots_verified"]
            for model_id in raw_integrity
        },
        "jobs_submitted": any(
            event.get("event")
            in ("JOB_ACCEPTED", "SUBMISSION_UNKNOWN", "JOB_ID_UNAVAILABLE")
            for event in events
        ),
        "sampler_initialized": any(
            event.get("event") == "SAMPLER_INITIALIZED" for event in events
        ),
        "test_accessed": False,
        "integrity_file_excludes_its_own_hash": True,
    }
    _write_json_replace(prep_integrity_path, final_integrity)
    print(
        json.dumps(
            {
                "report": str(OUTPUT_ROOT / NEW_OUTPUTS[0]),
                "measured_models": measured_models,
                "balanced_accuracy": {
                    model_id: physical_metrics[model_id]["balanced_accuracy"]
                    for model_id in measured_models
                },
                "slope_ci95": slope_ci,
                "jobs": job_ids,
                "actual_runtime_seconds": resource_usage[
                    "total_reported_actual_seconds"
                ],
                "integrity_files": len(final_files),
                "test_accessed": False,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return OUTPUT_ROOT / NEW_OUTPUTS[0]


if __name__ == "__main__":
    analyze()
