"""Exact Aer/MPS feature evaluation and finite-shot count evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import library as aer_library

from .mbrun_circuit import MBRunCircuit
from .observables import counts_to_features, feature_operators
from .scaling_spec import READOUT_BASES

if not hasattr(aer_library, "SaveExpectationValue") or not hasattr(
    QuantumCircuit, "save_expectation_value"
):
    raise RuntimeError("qiskit-aer expectation instructions are unavailable")


def _expectation_template(
    circuit: QuantumCircuit, n_qubits: int
) -> QuantumCircuit:
    template = circuit.copy()
    qubits = list(range(n_qubits))
    for index, operator in enumerate(feature_operators(n_qubits)):
        template.save_expectation_value(
            operator, qubits, label=f"feature_{index}"
        )
    return template


def exact_features(
    backend: Any,
    built: MBRunCircuit,
    input_rows: np.ndarray,
    quantum_parameters: np.ndarray,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    inputs = np.asarray(input_rows, dtype=np.float64)
    theta = np.asarray(quantum_parameters, dtype=np.float64)
    n_qubits = built.state_circuit.num_qubits
    if inputs.ndim != 2 or inputs.shape[1] != n_qubits:
        raise ValueError("Input rows must have one component per logical qubit")
    parameter_count = len(built.quantum_parameters)
    if theta.shape == (parameter_count,):
        theta_rows = np.broadcast_to(theta, (len(inputs), parameter_count))
    elif theta.shape == (len(inputs), parameter_count):
        theta_rows = theta
    else:
        raise ValueError("Quantum-parameter vector has an unexpected shape")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    template = _expectation_template(built.state_circuit, n_qubits)
    output = np.empty((len(inputs), 3 * (2 * n_qubits - 1)), dtype=np.float64)
    for start in range(0, len(inputs), batch_size):
        circuits = []
        for row, theta_row in zip(
            inputs[start : start + batch_size],
            theta_rows[start : start + batch_size],
        ):
            bindings = {
                parameter: float(value)
                for parameter, value in zip(built.input_parameters, row)
            }
            bindings.update(
                {
                    parameter: float(value)
                    for parameter, value in zip(
                        built.quantum_parameters, theta_row
                    )
                }
            )
            circuits.append(template.assign_parameters(bindings, inplace=False))
        result = backend.run(circuits, shots=1).result()
        for local_index in range(len(circuits)):
            data = result.data(local_index)
            output[start + local_index] = [
                float(np.real(data[f"feature_{index}"]))
                for index in range(output.shape[1])
            ]
    return output


def finite_shot_features(
    backend: Any,
    built: MBRunCircuit,
    input_rows: np.ndarray,
    quantum_parameters: np.ndarray,
    *,
    shots: int,
    simulator_seed: int,
    batch_size: int = 16,
) -> np.ndarray:
    inputs = np.asarray(input_rows, dtype=np.float64)
    theta = np.asarray(quantum_parameters, dtype=np.float64)
    n_qubits = built.state_circuit.num_qubits
    parameter_count = len(built.quantum_parameters)
    if inputs.ndim != 2 or inputs.shape[1] != n_qubits:
        raise ValueError("Input rows must have one component per logical qubit")
    if theta.shape != (parameter_count,):
        raise ValueError("Quantum-parameter vector has an unexpected shape")
    if shots < 1 or batch_size < 1:
        raise ValueError("shots and batch_size must be positive")
    output = np.empty((len(inputs), 3 * (2 * n_qubits - 1)), dtype=np.float64)
    for start in range(0, len(inputs), batch_size):
        stop = min(start + batch_size, len(inputs))
        for basis_index, basis in enumerate(READOUT_BASES):
            circuit_template = built.measured_circuits[basis]
            circuits = []
            for row in inputs[start:stop]:
                bindings = {
                    parameter: float(value)
                    for parameter, value in zip(built.input_parameters, row)
                }
                bindings.update(
                    {
                        parameter: float(value)
                        for parameter, value in zip(built.quantum_parameters, theta)
                    }
                )
                circuits.append(
                    circuit_template.assign_parameters(bindings, inplace=False)
                )
            result = backend.run(
                circuits,
                shots=shots,
                seed_simulator=simulator_seed + basis_index,
            ).result()
            for local_index in range(len(circuits)):
                counts = result.get_counts(local_index)
                start_col = basis_index * (2 * n_qubits - 1)
                output[start + local_index, start_col : start_col + 2 * n_qubits - 1] = (
                    _one_basis_counts(counts, n_qubits, shots)
                )
    return output


def _one_basis_counts(
    counts: dict[str, int], n_qubits: int, shots: int
) -> np.ndarray:
    from .observables import _basis_features

    if sum(counts.values()) != shots:
        raise RuntimeError("Simulator returned an unexpected shot total")
    features = _basis_features(counts, n_qubits)
    if not np.isfinite(features).all():
        raise RuntimeError("Non-finite simulated readout")
    return features


def counts_for_single_sample(
    counts_by_basis: dict[str, dict[str, int]],
    n_qubits: int,
    shots: int,
) -> np.ndarray:
    return counts_to_features(
        counts_by_basis, n_qubits, expected_shots=shots
    )
