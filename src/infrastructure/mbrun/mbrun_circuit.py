"""MB-RUN circuit builder and measurement-basis circuits."""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from .scaling_spec import MBRunSpec, READOUT_BASES


@dataclass(frozen=True)
class MBRunCircuit:
    state_circuit: QuantumCircuit
    input_parameters: tuple
    quantum_parameters: tuple
    measured_circuits: dict[str, QuantumCircuit]


def build_mbrun_circuit(
    spec: MBRunSpec, *, include_entanglement: bool | None = None
) -> MBRunCircuit:
    entanglement = (
        spec.entanglement if include_entanglement is None else include_entanglement
    )
    inputs = ParameterVector(f"x{spec.n_qubits}", spec.n_qubits)
    weights = ParameterVector(f"theta{spec.n_qubits}", spec.n_trainable_parameters)
    circuit = QuantumCircuit(spec.n_qubits, name=f"MBRUN_Q{spec.n_qubits}")
    parameter_index = 0

    for layer in range(spec.depth):
        for qubit in range(spec.n_qubits):
            circuit.ry(inputs[qubit], qubit)
            circuit.rz(inputs[qubit], qubit)
        for qubit in range(spec.n_qubits):
            circuit.ry(weights[parameter_index], qubit)
            circuit.rz(weights[parameter_index + 1], qubit)
            parameter_index += 2
        if entanglement:
            parity = layer % 2
            for left in range(parity, spec.n_qubits - 1, 2):
                circuit.cz(left, left + 1)

    measured: dict[str, QuantumCircuit] = {}
    for basis in READOUT_BASES:
        basis_circuit = circuit.copy()
        if basis == "X":
            for qubit in range(spec.n_qubits):
                basis_circuit.h(qubit)
        elif basis == "Y":
            for qubit in range(spec.n_qubits):
                basis_circuit.sdg(qubit)
                basis_circuit.h(qubit)
        basis_circuit.measure_all()
        measured[basis] = basis_circuit

    if parameter_index != spec.n_trainable_parameters:
        raise RuntimeError("MB-RUN trainable-parameter count mismatch")
    return MBRunCircuit(
        state_circuit=circuit,
        input_parameters=tuple(inputs),
        quantum_parameters=tuple(weights),
        measured_circuits=measured,
    )
