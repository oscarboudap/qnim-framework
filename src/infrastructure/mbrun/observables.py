"""Readout observable construction and strict count decoding."""

from __future__ import annotations

from typing import Mapping

import numpy as np
from qiskit.quantum_info import Pauli

from .scaling_spec import FEATURE_ORDER_VERSION, READOUT_BASES


def _pauli_label(n_qubits: int, paulis: Mapping[int, str]) -> str:
    label = ["I"] * n_qubits
    for qubit, pauli in paulis.items():
        label[n_qubits - 1 - qubit] = pauli
    return "".join(label)


def feature_operators(n_qubits: int) -> tuple[Pauli, ...]:
    operators = []
    for basis in READOUT_BASES:
        operators.extend(
            Pauli(_pauli_label(n_qubits, {qubit: basis}))
            for qubit in range(n_qubits)
        )
        operators.extend(
            Pauli(_pauli_label(n_qubits, {left: basis, left + 1: basis}))
            for left in range(n_qubits - 1)
        )
    return tuple(operators)


def feature_names(n_qubits: int) -> tuple[str, ...]:
    names = []
    for basis in READOUT_BASES:
        names.extend(f"{basis}{qubit}" for qubit in range(n_qubits))
        names.extend(
            f"{basis}{left}-{left + 1}" for left in range(n_qubits - 1)
        )
    return tuple(names)


def _basis_features(counts: Mapping[str, int], n_qubits: int) -> np.ndarray:
    total = sum(int(value) for value in counts.values())
    if total < 1:
        raise ValueError("Counts must contain at least one shot")
    single = np.zeros(n_qubits, dtype=np.float64)
    neighbors = np.zeros(n_qubits - 1, dtype=np.float64)
    for bitstring, count in counts.items():
        compact = "".join(str(bitstring).split())
        if len(compact) != n_qubits or set(compact) - {"0", "1"}:
            raise ValueError("Counts contain a malformed measurement bitstring")
        values = np.fromiter(
            (
                1.0 - 2.0 * int(compact[-(qubit + 1)])
                for qubit in range(n_qubits)
            ),
            dtype=np.float64,
            count=n_qubits,
        )
        single += int(count) * values
        neighbors += int(count) * values[:-1] * values[1:]
    return np.concatenate((single, neighbors)) / total


def counts_to_features(
    counts_by_basis: Mapping[str, Mapping[str, int]],
    n_qubits: int,
    *,
    expected_shots: int | None = None,
) -> np.ndarray:
    if tuple(counts_by_basis) != READOUT_BASES:
        raise ValueError(f"Counts must be ordered as {READOUT_BASES}")
    features = []
    for basis in READOUT_BASES:
        counts = counts_by_basis[basis]
        total = sum(int(value) for value in counts.values())
        if expected_shots is not None and total != expected_shots:
            raise ValueError(
                f"{basis}-basis counts total {total}, expected {expected_shots}"
            )
        features.append(_basis_features(counts, n_qubits))
    result = np.concatenate(features)
    if result.shape != (3 * (2 * n_qubits - 1),):
        raise RuntimeError(f"Unexpected readout shape for {FEATURE_ORDER_VERSION}")
    if not np.isfinite(result).all() or np.any(np.abs(result) > 1.0 + 1e-12):
        raise RuntimeError("Readout expectations are outside [-1, 1]")
    return result
