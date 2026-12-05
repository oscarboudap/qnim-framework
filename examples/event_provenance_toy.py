"""Reproduce a tiny provenance-aware dataset without PyCBC or external data."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.infrastructure import ligo_pca_adapter
from src.infrastructure.ligo_pca_adapter import LIGOPCAAdapter
from src.infrastructure.provenance_dataset import (
    generate_provenance_split,
    load_provenance_dataset,
    save_provenance_dataset,
)


def _toy_waveform(m1, m2, distance, duration, sample_rate, f_lower,
                  approximant, strict_physics):
    time = np.arange(int(duration * sample_rate)) / sample_rate
    return np.sin(2 * np.pi * 8 * time) * (m1 + m2) / distance, 1 / sample_rate


def main() -> None:
    adapter = LIGOPCAAdapter(
        n_components=1,
        n_pca_fit=1,
        waveform_duration=1.0,
        sample_rate=128,
        m_range=(20.0, 40.0),
        d_range=(100.0, 300.0),
        max_classes=3,
        strict_physics=True,
    )
    with patch.object(ligo_pca_adapter, "_generate_base_waveform", _toy_waveform):
        train = generate_provenance_split(adapter, ["train-event"], root_seed=123)
        validation = generate_provenance_split(
            adapter, ["validation-event"], root_seed=123
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = save_provenance_dataset(
                Path(temporary_directory) / "toy-v3", train, validation
            )
            loaded_train, loaded_validation, manifest = load_provenance_dataset(path)
            print(
                f"{manifest['dataset_version']}: "
                f"{len(loaded_train.records)} train rows, "
                f"{len(loaded_validation.records)} validation rows"
            )
            print(
                "TRAIN variants share event_id:",
                len({row["event_id"] for row in loaded_train.records}) == 1,
            )


if __name__ == "__main__":
    main()
