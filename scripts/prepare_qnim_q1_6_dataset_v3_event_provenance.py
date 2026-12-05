"""Create a fresh, provenance-aware waveform dataset from explicit source keys."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.infrastructure.ligo_pca_adapter import LIGOPCAAdapter
from src.infrastructure.provenance_dataset import (
    generate_provenance_split,
    save_provenance_dataset,
)


def prepare_dataset(config: dict[str, Any], output_directory: str | Path) -> Path:
    """Build TRAIN and validation only; source keys define the split unit."""
    adapter_config = config["adapter"]
    if adapter_config.get("strict_physics") is not True:
        raise ValueError("The provenance generator requires strict_physics=true")
    root_seed = config["root_seed"]
    train_keys = config["train_source_keys"]
    validation_keys = config["validation_source_keys"]
    if set(train_keys).intersection(validation_keys):
        raise ValueError("A source key cannot occur in both TRAIN and validation")

    adapter = LIGOPCAAdapter(**adapter_config)
    realizations = config.get("realization_ids", ["base"])
    domain_id = config.get("domain_id")
    train = generate_provenance_split(
        adapter, train_keys, root_seed, realizations, domain_id
    )
    validation = generate_provenance_split(
        adapter, validation_keys, root_seed, realizations, domain_id
    )
    return save_provenance_dataset(output_directory, train, validation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    arguments = parser.parse_args()
    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    output = prepare_dataset(config, arguments.output_directory)
    print(f"Created provenance dataset: {output}")


if __name__ == "__main__":
    main()
