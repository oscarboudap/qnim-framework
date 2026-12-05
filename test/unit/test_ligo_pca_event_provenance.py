import numpy as np
import pytest

from src.infrastructure import ligo_pca_adapter
from src.infrastructure.event_provenance import (
    assert_group_disjoint,
    audit_event_relationships,
    validate_provenance_records,
)
from src.infrastructure.ligo_pca_adapter import LIGOPCAAdapter
from src.infrastructure.provenance_dataset import (
    generate_provenance_split,
    load_provenance_dataset,
    save_provenance_dataset,
)


@pytest.fixture
def adapter(monkeypatch):
    def synthetic_waveform(m1, m2, distance, duration, sample_rate, f_lower,
                           approximant, strict_physics):
        time = np.arange(int(duration * sample_rate)) / sample_rate
        waveform = np.sin(2 * np.pi * 8 * time) * (m1 + m2) / distance
        return waveform, 1.0 / sample_rate

    monkeypatch.setattr(
        ligo_pca_adapter, "_generate_base_waveform", synthetic_waveform
    )
    return LIGOPCAAdapter(
        n_components=1,
        n_pca_fit=1,
        waveform_duration=1.0,
        sample_rate=128,
        m_range=(20.0, 40.0),
        d_range=(100.0, 300.0),
        max_classes=3,
        strict_physics=True,
    )


def test_source_and_variants_are_reproducible_and_share_event_id(adapter):
    source_a = adapter.create_source_event("toy-source-a", root_seed=19)
    source_b = adapter.create_source_event("toy-source-a", root_seed=19)
    source_other_seed = adapter.create_source_event("toy-source-a", root_seed=20)
    source_other = adapter.create_source_event("toy-source-b", root_seed=19)
    wave_a, record_a = adapter.generate_event_variant(source_a, 1, "repeat-0")
    wave_b, record_b = adapter.generate_event_variant(source_b, 1, "repeat-0")
    _, record_variant = adapter.generate_event_variant(source_a, 1, "repeat-1")

    assert source_a.event_id == source_b.event_id
    assert source_a.event_id != source_other_seed.event_id
    assert source_a.event_id != source_other.event_id
    assert np.array_equal(source_a.waveform, source_b.waveform)
    assert np.array_equal(wave_a, wave_b)
    assert record_a == record_b
    assert record_a["event_id"] == record_variant["event_id"]
    assert record_a["record_id"] != record_variant["record_id"]
    assert record_a["source_signal_sha256"] == record_variant["source_signal_sha256"]
    validate_provenance_records([record_a, record_variant])


def test_duplicate_variants_and_group_split_are_auditable(adapter):
    train = generate_provenance_split(adapter, ["train-source"], root_seed=7)
    validation = generate_provenance_split(adapter, ["validation-source"], root_seed=7)
    assert_group_disjoint(train.records, validation.records)

    audit = audit_event_relationships(train.records)
    assert len(audit["variants_by_event_id"]) == 1
    assert len(audit["duplicate_source_signal_sha256"]) == 1
    with pytest.raises(ValueError, match="groups overlap"):
        assert_group_disjoint(train.records, train.records)


def test_provenance_round_trip_preserves_rows_and_metadata(adapter, tmp_path):
    train = generate_provenance_split(adapter, ["train-source"], root_seed=13)
    validation = generate_provenance_split(adapter, ["validation-source"], root_seed=13)
    output = save_provenance_dataset(tmp_path / "toy-dataset", train, validation)
    loaded_train, loaded_validation, manifest = load_provenance_dataset(output)

    assert np.array_equal(loaded_train.X_raw, train.X_raw)
    assert np.array_equal(loaded_train.y, train.y)
    assert loaded_train.records == train.records
    assert np.array_equal(loaded_validation.X_raw, validation.X_raw)
    assert loaded_validation.records == validation.records
    assert manifest["root_seed"] == 13
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        save_provenance_dataset(output, train, validation)


def test_provenance_generation_requires_strict_physics(adapter):
    non_strict = LIGOPCAAdapter(
        n_components=1,
        n_pca_fit=1,
        waveform_duration=1.0,
        sample_rate=128,
        max_classes=1,
        strict_physics=False,
    )
    with pytest.raises(ValueError, match="strict_physics=True"):
        non_strict.create_source_event("toy-source", root_seed=1)
