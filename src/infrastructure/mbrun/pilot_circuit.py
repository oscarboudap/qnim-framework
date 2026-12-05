"""Low-parameter MB-RUN pilot circuit with the final ansatz layer trainable."""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from .mbrun_circuit import MBRunCircuit
from .scaling_spec import MBRunSpec, READOUT_BASES


PILOT_ACTIVE_LAYERS = (3,)


def build_pilot_circuit(
    spec: MBRunSpec,
    *,
    include_entanglement: bool = True,
) -> MBRunCircuit:
    inputs = ParameterVector(f"pilot_x{spec.n_qubits}", spec.n_qubits)
    weights = ParameterVector(f"pilot_theta{spec.n_qubits}", 2 * spec.n_qubits)
    circuit = QuantumCircuit(spec.n_qubits, name=f"MBRUN_PILOT_Q{spec.n_qubits}")
    parameter_index = 0

    for layer in range(spec.depth):
        for qubit in range(spec.n_qubits):
            circuit.ry(inputs[qubit], qubit)
            circuit.rz(inputs[qubit], qubit)
        if layer in PILOT_ACTIVE_LAYERS:
            for qubit in range(spec.n_qubits):
                circuit.ry(weights[parameter_index], qubit)
                circuit.rz(weights[parameter_index + 1], qubit)
                parameter_index += 2
        if include_entanglement:
            parity = layer % 2
            for left in range(parity, spec.n_qubits - 1, 2):
                circuit.cz(left, left + 1)

    measured = {}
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

    if parameter_index != len(weights):
        raise RuntimeError("Pilot circuit parameter count mismatch")
    return MBRunCircuit(
        state_circuit=circuit,
        input_parameters=tuple(inputs),
        quantum_parameters=tuple(weights),
        measured_circuits=measured,
    )
