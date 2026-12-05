"""Validation helpers for source-event provenance and leakage-safe splits."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


_REQUIRED_FIELDS = {
    "record_id",
    "event_id",
    "source_key",
    "class_id",
    "generation_seed",
    "source_generation_seed",
    "root_seed",
    "realization_id",
    "source_template_id",
    "source_parameters",
    "generator_configuration",
    "injection_parameters",
    "generator_version",
    "domain_id",
    "group_id",
    "generator_config_sha256",
    "source_signal_sha256",
    "signal_sha256",
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def stable_event_id(source_namespace: str, source_key: str) -> str:
    """Return a stable source-event UUID; the key must identify a source, not a row."""
    if not source_namespace.strip() or not source_key.strip():
        raise ValueError("Source namespace and source key must be non-empty")
    identity = json.dumps(
        [source_namespace, source_key], ensure_ascii=True, separators=(",", ":")
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"qnim-source-event:{identity}"))


def stable_record_id(event_id: str, class_id: int, realization_id: str) -> str:
    """Return a stable realization ID while keeping variants under event_id."""
    if not event_id.strip() or not realization_id.strip():
        raise ValueError("event_id and realization_id must be non-empty")
    if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0:
        raise ValueError("class_id must be a non-negative integer")
    return str(
        uuid.uuid5(
            uuid.UUID(event_id),
            f"class={class_id};realization={realization_id}",
        )
    )


def derive_generation_seed(
    root_seed: int, event_id: str, record_id: str
) -> int:
    """Derive a reproducible per-realization seed without using row order."""
    if (
        isinstance(root_seed, bool)
        or not isinstance(root_seed, int)
        or root_seed < 0
    ):
        raise ValueError("root_seed must be a non-negative integer")
    if not event_id.strip() or not record_id.strip():
        raise ValueError("event_id and record_id must be non-empty")
    material = f"{root_seed}\0{event_id}\0{record_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big")


def validate_provenance_records(records: Sequence[Mapping[str, Any]]) -> None:
    """Validate required provenance fields and uniqueness of output record IDs."""
    record_ids: set[str] = set()
    for index, record in enumerate(records):
        missing = _REQUIRED_FIELDS.difference(record)
        if missing:
            raise ValueError(f"Record {index} missing fields: {sorted(missing)}")
        for field in (
            "record_id",
            "event_id",
            "source_key",
            "generator_version",
            "realization_id",
        ):
            value = record[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Record {index} has invalid {field}")
        record_id = record["record_id"]
        if record_id in record_ids:
            raise ValueError(f"Duplicate record_id: {record_id}")
        record_ids.add(record_id)
        class_id = record["class_id"]
        if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0:
            raise ValueError(f"Record {index} has invalid class_id")
        for field in ("generation_seed", "source_generation_seed", "root_seed"):
            seed = record[field]
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError(f"Record {index} has invalid {field}")
        for field in ("source_template_id", "domain_id"):
            value = record[field]
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"Record {index} has invalid {field}")
        group_id = record["group_id"]
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"Record {index} has invalid group_id")
        for field in (
            "source_parameters",
            "generator_configuration",
            "injection_parameters",
        ):
            parameters = record[field]
            if not isinstance(parameters, Mapping):
                raise ValueError(f"Record {index} {field} must be an object")
            try:
                json.dumps(parameters, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Record {index} {field} are not finite JSON"
                ) from error
        configuration_hash = hashlib.sha256(
            json.dumps(
                record["generator_configuration"],
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        if configuration_hash != record["generator_config_sha256"]:
            raise ValueError(f"Record {index} generator configuration hash mismatch")
        for field in (
            "generator_config_sha256",
            "source_signal_sha256",
            "signal_sha256",
        ):
            value = record[field]
            if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
                raise ValueError(f"Record {index} has invalid {field}")


def audit_event_relationships(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, list[str]]]:
    """Report exact signal duplicates and multi-record source-event variants."""
    validate_provenance_records(records)
    by_signal: dict[str, list[str]] = defaultdict(list)
    by_source_signal: dict[str, list[str]] = defaultdict(list)
    by_event: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_signal[record["signal_sha256"]].append(record["record_id"])
        by_source_signal[record["source_signal_sha256"]].append(
            record["record_id"]
        )
        by_event[record["event_id"]].append(record)
    duplicate_signals = {
        digest: sorted(record_ids)
        for digest, record_ids in by_signal.items()
        if len(record_ids) > 1
    }
    duplicate_sources = {
        digest: sorted(record_ids)
        for digest, record_ids in by_source_signal.items()
        if len(record_ids) > 1
    }
    variants = {}
    for event_id, event_records in by_event.items():
        signatures = {
            (
                int(record["class_id"]),
                json.dumps(
                    record["injection_parameters"],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
            for record in event_records
        }
        if len(signatures) > 1:
            variants[event_id] = sorted(
                record["record_id"] for record in event_records
            )
    return {
        "duplicate_signal_sha256": duplicate_signals,
        "duplicate_source_signal_sha256": duplicate_sources,
        "variants_by_event_id": variants,
    }


def assert_group_disjoint(
    train_records: Sequence[Mapping[str, Any]],
    evaluation_records: Sequence[Mapping[str, Any]],
) -> None:
    """Reject train/evaluation splits that share a source event_id."""
    validate_provenance_records(train_records)
    validate_provenance_records(evaluation_records)
    train_events = {record["event_id"] for record in train_records}
    evaluation_events = {record["event_id"] for record in evaluation_records}
    train_groups = {record["group_id"] for record in train_records}
    evaluation_groups = {record["group_id"] for record in evaluation_records}
    event_overlap = train_events.intersection(evaluation_events)
    group_overlap = train_groups.intersection(evaluation_groups)
    record_overlap = {
        record["record_id"] for record in train_records
    }.intersection(record["record_id"] for record in evaluation_records)
    if event_overlap or group_overlap or record_overlap:
        overlap = sorted(event_overlap.union(group_overlap).union(record_overlap))
        raise ValueError(f"Source event groups overlap across splits: {overlap}")
