import hashlib

import pytest

from src.infrastructure.event_provenance import (
    assert_group_disjoint,
    audit_event_relationships,
    derive_generation_seed,
    stable_event_id,
    stable_record_id,
    validate_provenance_records,
)


def _record(
    record_id,
    event_id,
    *,
    class_id=0,
    parameters=None,
    signal_hash=None,
):
    digest = signal_hash or f"{int(record_id[-1], 16):064x}"
    return {
        "record_id": record_id,
        "event_id": event_id,
        "source_key": event_id,
        "class_id": class_id,
        "generation_seed": 42,
        "source_generation_seed": 41,
        "root_seed": 7,
        "realization_id": "base",
        "source_template_id": "template-a",
        "source_parameters": {"mass": 30.0},
        "generator_configuration": {"version": "test-1"},
        "injection_parameters": parameters or {},
        "generator_version": "test-1",
        "domain_id": "synthetic",
        "group_id": event_id,
        "generator_config_sha256": hashlib.sha256(
            b'{"version":"test-1"}'
        ).hexdigest(),
        "source_signal_sha256": "a" * 64,
        "signal_sha256": digest,
    }


def test_record_ids_are_unique_while_event_ids_may_group_variants():
    event_id = stable_event_id("synthetic-source", "source-001")
    records = [
        _record("00000000-0000-0000-0000-000000000001", event_id),
        _record(
            "00000000-0000-0000-0000-000000000002",
            event_id,
            class_id=1,
            parameters={"alpha": 0.1},
        ),
    ]

    validate_provenance_records(records)

    with pytest.raises(ValueError, match="Duplicate record_id"):
        validate_provenance_records([records[0], records[0]])


def test_event_ids_and_generation_seeds_are_reproducible_not_row_based():
    first = stable_event_id("catalog", "GW-source-19")
    second = stable_event_id("catalog", "GW-source-19")

    assert first == second
    assert first != stable_event_id("catalog", "GW-source-20")
    assert derive_generation_seed(7, first, "variant-x") == derive_generation_seed(
        7, second, "variant-x"
    )
    assert derive_generation_seed(7, first, "variant-x") != derive_generation_seed(
        7, first, "variant-y"
    )
    assert stable_record_id(first, 1, "base") == stable_record_id(first, 1, "base")
    assert stable_record_id(first, 1, "base") != stable_record_id(first, 1, "repeat")


def test_audit_detects_duplicate_signals_and_same_event_variants():
    event_id = stable_event_id("synthetic-source", "source-002")
    duplicate_hash = "b" * 64
    different_event_id = stable_event_id("synthetic-source", "source-003")
    records = [
        _record(
            "00000000-0000-0000-0000-000000000001",
            event_id,
            signal_hash=duplicate_hash,
        ),
        _record(
            "00000000-0000-0000-0000-000000000002",
            event_id,
            class_id=2,
            parameters={"mode": "21"},
            signal_hash=duplicate_hash,
        ),
        {
            **_record(
                "00000000-0000-0000-0000-000000000003",
                different_event_id,
            ),
            "source_signal_sha256": "a" * 64,
        },
    ]

    audit = audit_event_relationships(records)

    assert audit["duplicate_signal_sha256"] == {
        duplicate_hash: [
            "00000000-0000-0000-0000-000000000001",
            "00000000-0000-0000-0000-000000000002",
        ]
    }
    assert audit["variants_by_event_id"] == {
        event_id: [
            "00000000-0000-0000-0000-000000000001",
            "00000000-0000-0000-0000-000000000002",
        ]
    }
    assert audit["duplicate_source_signal_sha256"] == {
        "a" * 64: [
            "00000000-0000-0000-0000-000000000001",
            "00000000-0000-0000-0000-000000000002",
            "00000000-0000-0000-0000-000000000003",
        ]
    }


def test_group_split_allows_disjoint_sources_and_rejects_shared_source():
    shared = stable_event_id("synthetic-source", "source-003")
    other = stable_event_id("synthetic-source", "source-004")
    train = [_record("00000000-0000-0000-0000-000000000001", shared)]
    evaluation = [_record("00000000-0000-0000-0000-000000000002", other)]

    assert_group_disjoint(train, evaluation)

    with pytest.raises(ValueError, match="groups overlap"):
        assert_group_disjoint(
            train,
            [
                _record(
                    "00000000-0000-0000-0000-000000000003",
                    shared,
                    class_id=1,
                )
            ],
        )
    with pytest.raises(ValueError, match="groups overlap"):
        assert_group_disjoint(
            train,
            [
                {
                    **_record(
                        "00000000-0000-0000-0000-000000000004",
                        other,
                    ),
                    "group_id": shared,
                }
            ],
        )
