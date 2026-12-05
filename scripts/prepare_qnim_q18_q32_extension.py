"""Train, compile, and budget-gate the Q18/Q20/Q24/Q32 QPU extension."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_qnim_integer_scaling as integer  # noqa: E402
import prepare_qnim_physical_scaling as physical  # noqa: E402
from run_qnim_aer_scaling_study_v2 import READOUT_BASES, load_train_only  # noqa: E402

OUTPUT_ROOT = (
    ROOT
    / "results"
    / "hardware_research"
    / "qnim_v2_real_qpu"
    / "physical_scaling"
    / "q18_to_q32_extension"
)
MODEL_SIZES = (18, 20, 24, 32)
MODEL_IDS = tuple(f"Q{size}_50" for size in MODEL_SIZES)
LAYOUT_SIZES = (8, 12, 16, *MODEL_SIZES)
LAYOUT_BEAM_WIDTH = 5_000


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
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


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _audit_previous_campaign(
    model_manifest: dict[str, Any],
    integrity: dict[str, Any],
    selected_rows: list[int],
    y_validation: np.ndarray,
) -> dict[str, Any]:
    if (
        model_manifest.get("dataset_id") != "QNIM_Q1_6_DATASET_V2_PCA64"
        or model_manifest.get("test_accessed") is not False
        or integrity.get("test_accessed") is not False
    ):
        raise ValueError("Previous campaign dataset or TEST-access status is incompatible")

    circuit_path = integer.CAMPAIGN_DIR / "QNIM_SCALING_CIRCUIT_MANIFEST.json"
    circuit_manifest = json.loads(circuit_path.read_text(encoding="utf-8"))
    if (
        circuit_manifest.get("backend") != physical.BACKEND_NAME
        or circuit_manifest.get("instance") != physical.INSTANCE_NAME
        or circuit_manifest.get("pubs_per_model") != physical.PUBS_PER_MODEL
        or circuit_manifest.get("shots_per_pub") != physical.SHOTS
    ):
        raise ValueError("Previous physical campaign protocol is incompatible")

    artifact_hashes = integrity.get("artifacts_sha256")
    if not isinstance(artifact_hashes, dict) or not artifact_hashes:
        raise ValueError("Previous campaign integrity hashes are unavailable")
    for relative, expected_hash in artifact_hashes.items():
        path = ROOT / Path(relative)
        if not path.is_file() or integer._sha256(path) != expected_hash:
            raise ValueError(f"Previous campaign artifact hash mismatch: {relative}")

    rows_set = set(selected_rows)
    if len(rows_set) != physical.N_EXAMPLES:
        raise ValueError("Previous validation selection is not unique")
    previous_audit = model_manifest.get("historical_physical_point_audit", {})
    expected_historical_jobs = {
        "Q8_50": "dc4v75lhdvas73bqe010",
        "Q12_50": "dc4v7l6q4uuc73a9hrgg",
    }
    for model_id, job_id in expected_historical_jobs.items():
        entry = previous_audit.get(model_id, {})
        if (
            entry.get("job_id") != job_id
            or entry.get("job_status") != "DONE"
            or entry.get("pubs_verified") != physical.PUBS_PER_MODEL
            or entry.get("shots_verified") != physical.PUBS_PER_MODEL * physical.SHOTS
            or entry.get("selected_rows_verified") != physical.N_EXAMPLES
        ):
            raise ValueError(f"{model_id} historical physical point is not verified")

    run_id = integrity.get("run_id")
    job_ids = integrity.get("new_physical_job_ids", {})
    execution_dir = integer.CAMPAIGN_DIR / "executions" / str(run_id)
    expected_pairs = {
        (row, basis) for row in selected_rows for basis in READOUT_BASES
    }
    for model_id in ("Q10_50", "Q14_50", "Q16_50"):
        job_id = job_ids.get(model_id)
        record_path = execution_dir / f"{model_id}_JOB_RECORD.json"
        raw_path = execution_dir / "raw_counts" / f"{model_id}_RAW_COUNTS.jsonl"
        if not job_id or not record_path.is_file() or not raw_path.is_file():
            raise ValueError(f"{model_id} prior job record or counts are missing")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        raw_hash = integer._sha256(raw_path)
        if (
            record.get("job_id") != job_id
            or record.get("model_id") != model_id
            or record.get("final_status") != "DONE"
            or record.get("pubs_received") != physical.PUBS_PER_MODEL
            or record.get("shots_received_total") != physical.PUBS_PER_MODEL * physical.SHOTS
            or record.get("raw_counts_sha256") != raw_hash
        ):
            raise ValueError(f"{model_id} previous job record is inconsistent")
        with raw_path.open(encoding="utf-8") as stream:
            raw_rows = [json.loads(line) for line in stream if line.strip()]
        actual_pairs = {
            (int(row["validation_row"]), row["basis"]) for row in raw_rows
        }
        if len(raw_rows) != physical.PUBS_PER_MODEL or actual_pairs != expected_pairs:
            raise ValueError(f"{model_id} previous raw counts do not cover the frozen set")
        for row in raw_rows:
            row_index = int(row["validation_row"])
            if (
                row["model_id"] != model_id
                or row["job_id"] != job_id
                or int(row["true_label"]) != int(y_validation[row_index])
                or int(row["class_id"]) != int(y_validation[row_index])
                or int(row["shots_requested"]) != physical.SHOTS
                or int(row["shots_observed"]) != physical.SHOTS
                or sum(int(count) for count in row["counts"].values()) != physical.SHOTS
            ):
                raise ValueError(f"{model_id} previous raw-count provenance mismatch")

    print(
        f"Previous campaign integrity PASS: {len(artifact_hashes)} artifact hashes; "
        "Q8/Q12 historical points and Q10/Q14/Q16 raw results verified.",
        flush=True,
    )
    return previous_audit


def _require_current_quota_period(runtime: dict[str, Any]) -> None:
    period = runtime["account_usage"].get("usage_period")
    if not isinstance(period, dict):
        raise RuntimeError("IBM Runtime did not return a quota period")
    try:
        start = datetime.fromisoformat(period["start_time"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(period["end_time"].replace("Z", "+00:00"))
        captured_at = datetime.fromisoformat(
            runtime["captured_at_utc"].replace("Z", "+00:00")
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("IBM Runtime returned an invalid quota period") from exc
    if start >= end or abs(end - captured_at) > timedelta(minutes=2):
        raise RuntimeError(
            "IBM usage data is stale or its rolling quota period is inconsistent "
            "with the preflight capture time"
        )


def _train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    selected_rows: set[int],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    records: dict[str, dict[str, Any]] = {}
    metadata_rows = []
    aer_rows = []
    for n_qubits in MODEL_SIZES:
        model_id = f"Q{n_qubits}_50"
        model, metadata, predictions, elapsed = integer._train_new_model(
            model_id,
            n_qubits,
            X_train,
            y_train,
            X_validation,
            y_validation,
            output_root=OUTPUT_ROOT,
        )
        records[model_id] = model
        metadata["checkpoint_source"] = "new local seed-42 TRAIN-only training"
        metadata["wall_seconds"] = elapsed
        metadata_rows.append(metadata)
        aer_rows.extend(
            row
            for row in predictions
            if int(row["validation_row"]) in selected_rows
        )
        print(
            f"{model_id}: frozen checkpoint verified; "
            f"sha256={model['state_sha256']}; elapsed={elapsed:.1f}s",
            flush=True,
        )
    expected_rows = len(MODEL_SIZES) * physical.N_EXAMPLES
    if len(aer_rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} selected Aer reference rows, got {len(aer_rows)}"
        )
    return records, metadata_rows, aer_rows


def _resume_trained_models(
    selected_rows: list[int], y_validation: np.ndarray
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    ledger = OUTPUT_ROOT / "QNIM_SCALING_JOB_LEDGER.jsonl"
    if (
        not ledger.is_file()
        or ledger.stat().st_size != 0
        or any((OUTPUT_ROOT / "executions").iterdir())
        or not (
            OUTPUT_ROOT / "calibration" / "QNIM_SCALING_CALIBRATION.json"
        ).is_file()
        or set(
            path.name
            for path in (OUTPUT_ROOT / "circuits").iterdir()
            if path.is_dir()
        )
        - set(MODEL_IDS)
        or any(
            path.is_file() and path.suffix.casefold() != ".qpy"
            for path in (OUTPUT_ROOT / "circuits").rglob("*")
        )
        or any(
            (OUTPUT_ROOT / name).exists()
            for name in (
                "QNIM_SCALING_PREFLIGHT.json",
                "QNIM_SCALING_MODEL_MANIFEST.json",
                "QNIM_SCALING_CIRCUIT_MANIFEST.json",
                "QNIM_SCALING_RESOURCE_USAGE.json",
                "QNIM_SCALING_INTEGRITY.json",
            )
        )
    ):
        raise RuntimeError("Existing extension is not a training-only resumable state")
    if (
        set(path.name for path in (OUTPUT_ROOT / "checkpoints").iterdir() if path.is_dir())
        != set(MODEL_IDS)
        or not (OUTPUT_ROOT / "QNIM_SCALING_AER_REFERENCE_PREDICTIONS.csv").is_file()
        or not (OUTPUT_ROOT / "QNIM_SCALING_MODEL_TRAINING_LOGS.csv").is_file()
        or set(path.name for path in (OUTPUT_ROOT / "training_logs").iterdir())
        != {f"{model_id}_TRAINING.csv" for model_id in MODEL_IDS}
    ):
        raise RuntimeError("Existing extension is missing expected training artifacts")

    records: dict[str, dict[str, Any]] = {}
    metadata_rows = []
    for model_id, n_qubits in zip(MODEL_IDS, MODEL_SIZES):
        model_dir = OUTPUT_ROOT / "checkpoints" / model_id
        state_path = model_dir / "model_state.npz"
        manifest_path = model_dir / "checkpoint_manifest.json"
        checkpoint = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            checkpoint.get("model_id") != model_id
            or checkpoint.get("qubits") != n_qubits
            or checkpoint.get("seed") != 42
            or checkpoint.get("completed_steps") != 50
            or checkpoint.get("test_accessed") is not False
            or checkpoint.get("ibm_jobs_submitted") is not False
            or integer._sha256(state_path) != checkpoint.get("checkpoint_sha256")
        ):
            raise ValueError(f"{model_id} saved checkpoint is incomplete or inconsistent")
        with np.load(state_path, allow_pickle=False) as archive:
            state = {key: np.array(archive[key]) for key in archive.files}
        if checkpoint.get("component_sha256") != {
            key: integer._array_sha256(value) for key, value in state.items()
        }:
            raise ValueError(f"{model_id} checkpoint component hashes do not match")
        _, circuit_info = integer.build_measurement_circuits(n_qubits)
        records[model_id] = {
            "model_id": model_id,
            "checkpoint_id": model_id,
            "n_qubits": n_qubits,
            "steps": 50,
            "state": state,
            "state_sha256": checkpoint["checkpoint_sha256"],
            "component_sha256": checkpoint["component_sha256"],
            "checkpoint_manifest_sha256": integer._sha256(manifest_path),
        }
        metadata_rows.append(
            {
                **checkpoint,
                "checkpoint_source": "new local seed-42 TRAIN-only training",
                "resumed_from_verified_checkpoint": True,
                "circuit_info": {
                    key: value
                    for key, value in circuit_info.items()
                    if key not in {"circuits", "input_parameters", "quantum_parameters"}
                },
            }
        )

    aer_path = OUTPUT_ROOT / "QNIM_SCALING_AER_REFERENCE_PREDICTIONS.csv"
    with aer_path.open(encoding="utf-8", newline="") as stream:
        aer_rows = list(csv.DictReader(stream))
    expected = {(model_id, row) for model_id in MODEL_IDS for row in selected_rows}
    actual = set()
    for row in aer_rows:
        model_id = row["model_id"]
        validation_row = int(row["validation_row"])
        key = (model_id, validation_row)
        probabilities = np.asarray(
            [float(row[f"probability_class_{index:02d}"]) for index in range(physical.N_CLASSES)]
        )
        predicted_label = int(row["predicted_label"])
        correct_value = row["correct"].strip().casefold()
        if (
            key not in expected
            or key in actual
            or int(row["true_label"]) != int(y_validation[validation_row])
            or row["example_id"] != f"val_{validation_row:04d}"
            or not np.isfinite(probabilities).all()
            or not np.isclose(probabilities.sum(), 1.0)
            or predicted_label != int(probabilities.argmax())
            or correct_value not in {"true", "false"}
            or (correct_value == "true")
            != (predicted_label == int(y_validation[validation_row]))
        ):
            raise ValueError("Saved Aer/MPS predictions fail resume validation")
        actual.add(key)
    if actual != expected:
        raise ValueError("Saved Aer/MPS predictions are incomplete")
    return records, metadata_rows, aer_rows


def _resume_layout(
    qubits: dict[int, dict[str, float]],
    cz: dict[tuple[int, int], dict[str, float]],
    models: dict[str, dict[str, Any]],
    selected_rows: list[int],
    y_validation: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    snapshot_path = OUTPUT_ROOT / "calibration" / "QNIM_SCALING_CALIBRATION.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    backend_snapshot = snapshot.get("backend", {})
    if (
        not isinstance(backend_snapshot, dict)
        or backend_snapshot.get("name") != physical.BACKEND_NAME
        or snapshot.get("instance_alias") != physical.INSTANCE_NAME
        or snapshot.get("sampler_initialized") is not False
        or snapshot.get("jobs_submitted") is not False
        or snapshot.get("secrets_included") is not False
    ):
        raise RuntimeError("Saved calibration snapshot is not submission-pristine")
    search = snapshot.get("layout_search", {})
    route_comparison = snapshot.get("layout_search_comparison", {})
    candidates = search.get("top_candidates", [])
    if not candidates or search.get("sizes") != list(LAYOUT_SIZES):
        raise ValueError("Saved nested-layout search is incomplete")
    selected_path = [int(qubit) for qubit in candidates[0]["layout"]]
    if len(selected_path) != LAYOUT_SIZES[-1] or len(set(selected_path)) != len(selected_path):
        raise ValueError("Saved nested physical route is invalid")
    layouts = {f"Q{size}": selected_path[:size] for size in LAYOUT_SIZES}
    for size in LAYOUT_SIZES:
        physical._check_calibration(
            {"physical_layout": layouts[f"Q{size}"]}, qubits, cz
        )

    circuits_root = OUTPUT_ROOT / "circuits"
    for model_dir in circuits_root.iterdir():
        if not model_dir.is_dir():
            raise RuntimeError("Unexpected file in the partial circuits directory")
        model_id = model_dir.name
        if model_id not in MODEL_IDS:
            raise RuntimeError(f"Unexpected partial circuit directory: {model_id}")
        n_qubits = int(model_id[1:].split("_")[0])
        seen_pub_indices = set()
        for path in model_dir.iterdir():
            with path.open("rb") as stream:
                circuits = physical.qpy.load(stream)
            if len(circuits) != 1:
                raise ValueError(f"{path.name} is not a single-circuit QPY file")
            circuit = circuits[0]
            metadata = circuit.metadata or {}
            row = int(metadata.get("validation_row", -1))
            basis = metadata.get("basis")
            pub_index = (
                selected_rows.index(row) * len(READOUT_BASES) + READOUT_BASES.index(basis)
                if row in selected_rows and basis in READOUT_BASES
                else -1
            )
            if (
                path.suffix.casefold() != ".qpy"
                or path.stem != circuit.name
                or metadata.get("model_id") != model_id
                or metadata.get("checkpoint_sha256")
                != models[model_id]["state_sha256"]
                or metadata.get("seed") != 42
                or basis not in READOUT_BASES
                or row not in selected_rows
                or metadata.get("class_id") != int(y_validation[row])
                or metadata.get("shots") != physical.SHOTS
                or not 0 <= pub_index < physical.PUBS_PER_MODEL
                or pub_index in seen_pub_indices
                or circuit.layout is None
                or circuit.layout.final_index_layout(filter_ancillas=True)
                != layouts[f"Q{n_qubits}"]
            ):
                raise ValueError(f"{model_id} partial QPY provenance or layout is invalid")
            seen_pub_indices.add(pub_index)
    chosen_search = {
        "layouts": layouts,
        "selected_path": selected_path,
        "search": search,
    }
    return chosen_search, route_comparison


def _select_layout(
    backend: Any,
    qubits: dict[int, dict[str, float]],
    cz: dict[tuple[int, int], dict[str, float]],
    previous_path: tuple[int, ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    prefix_candidate = None
    prefix_attempts = []
    for prefix_length in range(min(len(previous_path), LAYOUT_SIZES[-1]), 7, -1):
        try:
            prefix_candidate = physical._choose_nested_layout(
                backend,
                qubits,
                cz,
                sizes=LAYOUT_SIZES,
                fixed_prefix=previous_path[:prefix_length],
                beam_width=LAYOUT_BEAM_WIDTH,
            )
        except RuntimeError as exc:
            prefix_attempts.append(
                {
                    "preserved_prefix_length": prefix_length,
                    "status": "no_extendable_path",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        prefix_attempts.append(
            {
                "preserved_prefix_length": prefix_length,
                "status": "extendable",
                "score": prefix_candidate["search"]["top_candidates"][0]["score"],
            }
        )
        break

    global_candidate = physical._choose_nested_layout(
        backend,
        qubits,
        cz,
        sizes=LAYOUT_SIZES,
        beam_width=LAYOUT_BEAM_WIDTH,
    )
    prefix_best = (
        prefix_candidate["search"]["top_candidates"][0]
        if prefix_candidate is not None
        else None
    )
    global_best = global_candidate["search"]["top_candidates"][0]
    if prefix_candidate is not None and (
        prefix_best["score"] <= global_best["score"]
    ):
        return prefix_candidate, {
            "selected_search": "preserved_previous_Q16_prefix",
            "previous_prefix_attempts": prefix_attempts,
            "previous_prefix_best_score": prefix_best["score"],
            "global_best_score": global_best["score"],
            "global_top_candidates": global_candidate["search"]["top_candidates"],
        }
    return global_candidate, {
        "selected_search": "global_calibration_weighted_search",
        "previous_prefix_attempts": prefix_attempts,
        "previous_prefix_best_score": prefix_best["score"] if prefix_best else None,
        "global_best_score": global_best["score"],
        "previous_prefix_top_candidates": (
            prefix_candidate["search"]["top_candidates"] if prefix_candidate else []
        ),
    }


def main() -> None:
    resuming = OUTPUT_ROOT.exists()

    X_train, y_train, train_source = load_train_only()
    X_validation, y_validation, _, dataset_manifest, _ = (
        physical._load_dataset_and_models()
    )
    if (
        train_source["dataset_id"] != dataset_manifest["dataset_id"]
        or train_source["dataset_manifest_sha256"]
        != integer._sha256(
            physical.DATASET_DIR / "dataset_manifest.json"
        )
    ):
        raise ValueError("TRAIN and VALIDATION came from different dataset manifests")
    if train_source["test_accessed"] is not False:
        raise RuntimeError("TRAIN-only source unexpectedly reports TEST access")

    previous_model_path = integer.CAMPAIGN_DIR / "QNIM_SCALING_MODEL_MANIFEST.json"
    previous_integrity_path = integer.CAMPAIGN_DIR / "QNIM_SCALING_INTEGRITY.json"
    previous_model_manifest = json.loads(previous_model_path.read_text(encoding="utf-8"))
    previous_integrity = json.loads(previous_integrity_path.read_text(encoding="utf-8"))
    if (
        previous_model_manifest.get("dataset_manifest_sha256")
        != train_source["dataset_manifest_sha256"]
    ):
        raise ValueError("Previous campaign used a different immutable dataset manifest")
    selection = previous_model_manifest["validation_selection"]
    selected_rows = [int(row) for row in selection["rows"]]
    if (
        len(selected_rows) != physical.N_EXAMPLES
        or len(set(selected_rows)) != physical.N_EXAMPLES
        or not np.array_equal(
            np.bincount(y_validation[selected_rows], minlength=physical.N_CLASSES),
            np.full(physical.N_CLASSES, physical.EXAMPLES_PER_CLASS),
        )
    ):
        raise ValueError("Previous campaign's frozen validation selection is invalid")
    if previous_model_manifest.get("test_accessed") is not False:
        raise RuntimeError("Previous campaign manifest reports TEST access")

    previous_entries = {
        model["model_id"]: model for model in previous_model_manifest["models"]
    }
    previous_path = tuple(previous_entries["Q16_50"]["physical_layout"])
    if previous_path != integer.LAYOUT_PATH:
        raise ValueError("Previous Q16 layout differs from the verified route")
    historical_audit = _audit_previous_campaign(
        previous_model_manifest,
        previous_integrity,
        selected_rows,
        y_validation,
    )
    if resuming:
        model_records, model_metadata, aer_rows = _resume_trained_models(
            selected_rows, y_validation
        )

    service = physical._connect_runtime()
    backend = service.backend(physical.BACKEND_NAME)
    initial_runtime = physical._runtime_preflight(service, backend)
    _require_current_quota_period(initial_runtime)
    if (
        not initial_runtime["backend"]["operational"]
        or initial_runtime["backend"]["pending_jobs_returned_by_service"]
    ):
        raise RuntimeError("Backend unavailable or pending jobs exist during preparation")
    qubits, cz = physical._calibration_maps(backend)
    previous_summary = {"physical_layout": list(previous_path)}
    physical._check_calibration(previous_summary, qubits, cz)

    if not resuming:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
        for name in ("circuits", "checkpoints", "training_logs", "executions", "calibration"):
            (OUTPUT_ROOT / name).mkdir()
        (OUTPUT_ROOT / "QNIM_SCALING_JOB_LEDGER.jsonl").touch(exist_ok=False)
        model_records, model_metadata, aer_rows = _train_models(
            X_train, y_train, X_validation, y_validation, set(selected_rows)
        )
        _write_csv(
            OUTPUT_ROOT / "QNIM_SCALING_AER_REFERENCE_PREDICTIONS.csv",
            aer_rows,
            [
                "model_id",
                "validation_row",
                "example_id",
                "true_label",
                "predicted_label",
                "correct",
                "true_label_probability",
                "prediction_confidence",
                *[f"probability_class_{index:02d}" for index in range(physical.N_CLASSES)],
            ],
        )
        training_rows = [
            row
            for path in sorted((OUTPUT_ROOT / "training_logs").glob("*.csv"))
            for row in csv.DictReader(path.open(encoding="utf-8", newline=""))
        ]
        _write_csv(
            OUTPUT_ROOT / "QNIM_SCALING_MODEL_TRAINING_LOGS.csv",
            training_rows,
            [
                "model_id",
                "step",
                "loss_plus",
                "loss_minus",
                "paired_loss",
                "update_norm",
                "theta_norm",
                "elapsed_seconds",
            ],
        )

    qubits, cz = physical._calibration_maps(backend)
    if resuming:
        chosen_search, route_comparison = _resume_layout(
            qubits, cz, model_records, selected_rows, y_validation
        )
    else:
        chosen_search, route_comparison = _select_layout(
            backend, qubits, cz, previous_path
        )
        route_comparison["previous_Q16_layout"] = list(previous_path)
    layouts = chosen_search["layouts"]
    layout_summaries = {
        f"Q{n}": physical._layout_components(
            tuple(chosen_search["selected_path"]), qubits, cz, sizes=(n,)
        )
        for n in MODEL_SIZES
    }
    for model_id in MODEL_IDS:
        model_records[model_id]["physical_layout"] = layouts[f"Q{int(model_id[1:].split('_')[0])}"]
        physical._check_calibration(
            {"physical_layout": model_records[model_id]["physical_layout"]},
            qubits,
            cz,
        )

    calibration_snapshot = physical._current_target_snapshot(backend)
    calibration_snapshot.update(
        {
            "instance_alias": physical.INSTANCE_NAME,
            "layout_source": route_comparison["selected_search"],
            "previous_Q16_layout": list(previous_path),
            "layout_search_comparison": route_comparison,
            "layout_search": chosen_search["search"],
            "layouts_by_model": layout_summaries,
            "sampler_initialized": False,
            "jobs_submitted": False,
        }
    )
    if resuming:
        resume_snapshot_path = (
            OUTPUT_ROOT / "calibration" / "QNIM_SCALING_CALIBRATION_RESUME.json"
        )
        if not resume_snapshot_path.exists():
            _write_json(resume_snapshot_path, calibration_snapshot)
    else:
        _write_json(
            OUTPUT_ROOT / "calibration" / "QNIM_SCALING_CALIBRATION.json",
            calibration_snapshot,
        )

    compile_models = [
        {
            key: model_records[model_id][key]
            for key in ("model_id", "n_qubits", "state", "state_sha256")
        }
        for model_id in MODEL_IDS
    ]
    entries_by_model, cost_by_model = physical._compile_models(
        backend,
        compile_models,
        X_validation,
        y_validation,
        selected_rows,
        layouts,
        output_root=OUTPUT_ROOT,
    )
    job_limits = physical._check_job_limits(entries_by_model, backend)
    if any(
        not job_limits[model_id]["all_documented_limits_pass"]
        for model_id in MODEL_IDS
    ):
        raise RuntimeError("One or more compiled models exceed documented job limits")

    runtime = physical._runtime_preflight(service, backend)
    _require_current_quota_period(runtime)
    estimates = integer._estimate_resources(runtime, cost_by_model, MODEL_IDS, backend)
    training_by_id = {row["model_id"]: row for row in model_metadata}
    model_entries = []
    circuit_entries = []
    for model_id in MODEL_IDS:
        n_qubits = int(model_id[1:].split("_")[0])
        model = model_records[model_id]
        info = training_by_id[model_id]["circuit_info"]
        model_entries.append(
            {
                **training_by_id[model_id],
                "model_id": model_id,
                "qubits": n_qubits,
                "n_qubits": n_qubits,
                "pca_components": n_qubits,
                "seed": 42,
                "spsa_steps": 50,
                "physical_layout": layouts[f"Q{n_qubits}"],
                "checkpoint_sha256": model["state_sha256"],
                "checkpoint_manifest_sha256": model["checkpoint_manifest_sha256"],
                "component_sha256": model["component_sha256"],
                "readout_feature_count": int(info["readout_features"]),
                "readout_hidden_size": int(info["hidden_size"]),
                "readout_parameters": int(info["mlp_parameters"]),
                "total_trainable_parameters": int(info["total_trainable_parameters"]),
                "compiled_pubs": entries_by_model[model_id],
            }
        )
        circuit_entries.append(
            {
                "model_id": model_id,
                "n_qubits": n_qubits,
                "layout": layouts[f"Q{n_qubits}"],
                "checkpoint_sha256": model["state_sha256"],
                "pubs": len(entries_by_model[model_id]),
            }
        )

    preflight = {
        **runtime,
        "dataset_id": dataset_manifest["dataset_id"],
        "models": list(MODEL_IDS),
        "validation_selection": selection,
        "layout_search_comparison": route_comparison,
        "budget_estimates": estimates,
        "job_limits": job_limits,
        "sampler_initialized": False,
        "sampler_run_called": False,
        "jobs_submitted": False,
        "test_accessed": False,
    }
    model_manifest = {
        "campaign_id": "QNIM_Q18_Q32_PHYSICAL_EXTENSION",
        "backend": physical.BACKEND_NAME,
        "instance": physical.INSTANCE_NAME,
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_manifest_sha256": train_source["dataset_manifest_sha256"],
        "validation_selection": selection,
        "protocol": {
            "examples": physical.N_EXAMPLES,
            "examples_per_class": physical.EXAMPLES_PER_CLASS,
            "classes": physical.N_CLASSES,
            "readout_bases": list(READOUT_BASES),
            "shots_per_pub": physical.SHOTS,
            "pubs_per_model": physical.PUBS_PER_MODEL,
            "training_seed": 42,
            "training_steps": 50,
            "test_accessed": False,
        },
        "models": model_entries,
        "historical_physical_point_audit": historical_audit,
        "layout_search_comparison": route_comparison,
        "sampler_initialized": False,
        "jobs_submitted": False,
        "test_accessed": False,
    }
    circuit_manifest = {
        "backend": physical.BACKEND_NAME,
        "instance": physical.INSTANCE_NAME,
        "total_compiled_pubs": len(MODEL_IDS) * physical.PUBS_PER_MODEL,
        "pubs_per_model": physical.PUBS_PER_MODEL,
        "shots_per_pub": physical.SHOTS,
        "models": circuit_entries,
        "sampler_initialized": False,
        "jobs_submitted": False,
    }
    resource_usage = {
        "captured_at_utc": runtime["captured_at_utc"],
        "available_seconds": runtime["account_usage"]["usage_remaining_seconds"],
        "available_ru": runtime["account_usage"]["usage_remaining_ru"],
        "estimated_models": estimates["per_model"],
        "selected_plan": estimates["selected_plan"],
        "full_sweep": estimates["full_sweep"],
        "reserve_fraction": 0.20,
        "jobs_submitted": False,
    }
    _write_json(OUTPUT_ROOT / "QNIM_SCALING_PREFLIGHT.json", preflight)
    _write_json(OUTPUT_ROOT / "QNIM_SCALING_MODEL_MANIFEST.json", model_manifest)
    _write_json(OUTPUT_ROOT / "QNIM_SCALING_CIRCUIT_MANIFEST.json", circuit_manifest)
    _write_json(OUTPUT_ROOT / "QNIM_SCALING_RESOURCE_USAGE.json", resource_usage)

    ledger_path = OUTPUT_ROOT / "QNIM_SCALING_JOB_LEDGER.jsonl"
    with ledger_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(
                {
                    "event": "PREFLIGHT_COMPLETE",
                    "captured_at_utc": runtime["captured_at_utc"],
                    "no_jobs_submitted": True,
                    "sampler_initialized": False,
                    "test_accessed": False,
                    "models_selected_by_budget": estimates["selected_plan"]["models"],
                },
                sort_keys=True,
            )
            + "\n"
        )
    files = integer._hash_tree(
        OUTPUT_ROOT, excluded={"QNIM_SCALING_INTEGRITY.json"}
    )
    integrity = {
        "campaign_id": "QNIM_Q18_Q32_PHYSICAL_EXTENSION",
        "files_sha256": files,
        "source_hashes": {
            "dataset_manifest_sha256": train_source["dataset_manifest_sha256"],
            "previous_model_manifest_sha256": integer._sha256(previous_model_path),
            "previous_integrity_sha256": integer._sha256(previous_integrity_path),
        },
        "models": list(MODEL_IDS),
        "selected_models_by_budget": estimates["selected_plan"]["models"],
        "jobs_submitted": False,
        "sampler_initialized": False,
        "test_accessed": False,
    }
    _write_json(OUTPUT_ROOT / "QNIM_SCALING_INTEGRITY.json", integrity)
    print(
        json.dumps(
            {
                "output_root": str(OUTPUT_ROOT),
                "models_prepared": list(MODEL_IDS),
                "selected_models_by_budget": estimates["selected_plan"]["models"],
                "estimated_seconds": estimates["selected_plan"]["estimated_seconds"],
                "estimated_ru": estimates["selected_plan"]["estimated_ru"],
                "jobs_submitted": False,
                "sampler_initialized": False,
                "test_accessed": False,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
