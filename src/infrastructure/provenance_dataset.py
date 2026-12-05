"""Generate and persist waveform datasets with source-event provenance."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.infrastructure.event_provenance import (
    assert_group_disjoint,
    validate_provenance_records,
)


DATASET_VERSION = "QNIM_Q1_6_DATASET_V3_EVENT_PROVENANCE"


@dataclass(frozen=True)
class ProvenanceSplit:
    X_raw: np.ndarray
    y: np.ndarray
    records: list[dict[str, Any]]


def _validate_split(split: ProvenanceSplit) -> None:
    if split.X_raw.ndim != 2 or split.y.ndim != 1:
        raise ValueError("X_raw must be 2-D and y must be 1-D")
    if split.X_raw.shape[0] != split.y.size or split.y.size != len(split.records):
        raise ValueError("Waveforms, labels, and provenance records must align by row")
    validate_provenance_records(split.records)
    if any(int(label) != record["class_id"] for label, record in zip(split.y, split.records)):
        raise ValueError("Dataset labels do not match provenance class_id")


def generate_provenance_split(
    adapter: Any,
    source_keys: Sequence[str],
    root_seed: int,
    realization_ids: Sequence[str] = ("base",),
    domain_id: str | None = None,
) -> ProvenanceSplit:
    """Generate all class variants for each source key, grouped by source event."""
    if (
        not source_keys
        or any(not isinstance(key, str) or not key.strip() for key in source_keys)
        or len(set(source_keys)) != len(source_keys)
    ):
        raise ValueError("source_keys must be non-empty and unique")
    if (
        not realization_ids
        or any(
            not isinstance(realization_id, str) or not realization_id.strip()
            for realization_id in realization_ids
        )
        or len(set(realization_ids)) != len(realization_ids)
    ):
        raise ValueError("realization_ids must be non-empty and unique")

    waveforms = []
    labels = []
    records = []
    for source_key in source_keys:
        source = adapter.create_source_event(
            source_key=source_key,
            root_seed=root_seed,
            domain_id=domain_id,
        )
        for class_id in range(adapter.n_classes):
            for realization_id in realization_ids:
                waveform, record = adapter.generate_event_variant(
                    source, class_id, realization_id
                )
                waveforms.append(waveform)
                labels.append(class_id)
                records.append(record)

    split = ProvenanceSplit(
        X_raw=np.stack(waveforms),
        y=np.asarray(labels, dtype=np.int64),
        records=records,
    )
    _validate_split(split)
    return split


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _save_split(root: Path, name: str, split: ProvenanceSplit) -> list[str]:
    _validate_split(split)
    np.save(root / f"X_{name}_raw.npy", split.X_raw, allow_pickle=False)
    np.save(root / f"y_{name}.npy", split.y, allow_pickle=False)
    _write_json(root / f"{name}_provenance.json", split.records)
    return [
        f"X_{name}_raw.npy",
        f"y_{name}.npy",
        f"{name}_provenance.json",
    ]


def save_provenance_dataset(
    output_directory: str | Path,
    train: ProvenanceSplit,
    validation: ProvenanceSplit,
) -> Path:
    """Persist a new dataset without overwriting existing results."""
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(f"Refusing to overwrite {output_directory}")
    assert_group_disjoint(train.records, validation.records)

    all_records = train.records + validation.records
    root_seeds = {record["root_seed"] for record in all_records}
    config_hashes = {record["generator_config_sha256"] for record in all_records}
    if len(root_seeds) != 1 or len(config_hashes) != 1:
        raise ValueError("Dataset records must share one root seed and generator config")

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_directory.name}-", dir=output_directory.parent
    ) as temporary_directory:
        staging = Path(temporary_directory) / output_directory.name
        staging.mkdir()
        files = _save_split(staging, "train", train)
        files.extend(_save_split(staging, "validation", validation))
        hashes = {name: _sha256_file(staging / name) for name in files}
        manifest = {
            "dataset_version": DATASET_VERSION,
            "generator_version": all_records[0]["generator_version"],
            "root_seed": next(iter(root_seeds)),
            "generator_config_sha256": next(iter(config_hashes)),
            "generator_configuration": all_records[0]["generator_configuration"],
            "row_alignment": (
                "row i in X and y corresponds to record i in the split provenance JSON"
            ),
            "splits": {
                "train": {
                    "rows": int(train.y.size),
                    "source_keys": sorted(
                        {record["source_key"] for record in train.records}
                    ),
                },
                "validation": {
                    "rows": int(validation.y.size),
                    "source_keys": sorted(
                        {record["source_key"] for record in validation.records}
                    ),
                },
            },
            "files_sha256": hashes,
        }
        _write_json(staging / "manifest.json", manifest)
        if output_directory.exists():
            raise FileExistsError(f"Refusing to overwrite {output_directory}")
        os.replace(staging, output_directory)
    return output_directory


def _load_split(root: Path, name: str) -> ProvenanceSplit:
    split = ProvenanceSplit(
        X_raw=np.load(root / f"X_{name}_raw.npy", allow_pickle=False),
        y=np.load(root / f"y_{name}.npy", allow_pickle=False),
        records=json.loads((root / f"{name}_provenance.json").read_text(encoding="utf-8")),
    )
    _validate_split(split)
    return split


def load_provenance_dataset(
    dataset_directory: str | Path,
) -> tuple[ProvenanceSplit, ProvenanceSplit, dict[str, Any]]:
    """Load a dataset only after verifying all listed file hashes and groups."""
    root = Path(dataset_directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_version") != DATASET_VERSION:
        raise ValueError("Unsupported provenance dataset version")
    file_hashes = manifest.get("files_sha256")
    if not isinstance(file_hashes, Mapping) or not file_hashes:
        raise ValueError("Manifest is missing file hashes")
    for name, expected_hash in file_hashes.items():
        if Path(name).name != name:
            raise ValueError(f"Invalid dataset file name in manifest: {name}")
        path = root / name
        if not path.is_file() or _sha256_file(path) != expected_hash:
            raise ValueError(f"Dataset file hash mismatch: {name}")
    train = _load_split(root, "train")
    validation = _load_split(root, "validation")
    assert_group_disjoint(train.records, validation.records)
    loaded_records = train.records + validation.records
    if any(record["root_seed"] != manifest.get("root_seed") for record in loaded_records):
        raise ValueError("Manifest root seed does not match provenance records")
    if any(
        record["generator_config_sha256"]
        != manifest.get("generator_config_sha256")
        for record in loaded_records
    ):
        raise ValueError("Manifest generator config hash does not match records")
    if manifest.get("generator_configuration") != loaded_records[0]["generator_configuration"]:
        raise ValueError("Manifest generator configuration does not match records")
    return train, validation, manifest
