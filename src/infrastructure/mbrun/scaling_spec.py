"""Frozen, size-scalable MB-RUN experiment configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


SUPPORTED_QUBITS = (8, 16, 24)
READOUT_BASES = ("X", "Y", "Z")
BRICKWORK_DEPTH = 4
FEATURE_ORDER_VERSION = "basis-major/local-then-neighbor-v1"


@dataclass(frozen=True)
class MBRunSpec:
    n_qubits: int
    depth: int = BRICKWORK_DEPTH
    n_components: int | None = None
    entanglement: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_qubits not in SUPPORTED_QUBITS:
            raise ValueError(f"n_qubits must be one of {SUPPORTED_QUBITS}")
        if self.depth != BRICKWORK_DEPTH:
            raise ValueError(f"MB-RUN depth is fixed at {BRICKWORK_DEPTH}")
        components = self.n_qubits if self.n_components is None else self.n_components
        if components != self.n_qubits:
            raise ValueError("MB-RUN uses one PCA component per logical qubit")
        object.__setattr__(self, "n_components", components)

    @property
    def n_trainable_parameters(self) -> int:
        return 2 * self.n_qubits * self.depth

    @property
    def n_readout_features(self) -> int:
        return 3 * (self.n_qubits + self.n_qubits - 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "n_trainable_parameters": self.n_trainable_parameters,
            "n_readout_features": self.n_readout_features,
            "readout_bases": list(READOUT_BASES),
            "feature_order_version": FEATURE_ORDER_VERSION,
            "ansatz": "L=4 modular brickwork re-uploading; RY/RZ; alternating nearest-neighbor CZ",
        }
