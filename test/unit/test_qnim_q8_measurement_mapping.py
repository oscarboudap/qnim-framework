import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives.containers import BitArray, DataBin
from qiskit.transpiler import Layout, TranspileLayout

from src.infrastructure import qiskit_vqc_trainer as trainer


KINGSTON_LAYOUT = [1, 2, 3, 16, 23, 22, 21, 20]
MARRAKESH_LAYOUT = [3, 4, 5, 6, 7, 8, 9, 10]


def _attach_layout(circuit, mapping):
    source = QuantumCircuit(len(mapping))
    circuit._layout = TranspileLayout(
        initial_layout=Layout(
            {source.qubits[index]: physical for index, physical in enumerate(mapping)}
        ),
        input_qubit_mapping={
            qubit: index for index, qubit in enumerate(source.qubits)
        },
        final_layout=None,
        _input_qubit_count=len(mapping),
        _output_qubit_list=circuit.qubits,
    )
    return circuit


def _physical_parameterized_circuit(mapping):
    source = QuantumCircuit(8)
    parameters = ParameterVector("x", 8)
    for index, parameter in enumerate(parameters):
        source.ry(parameter, index)
    physical = QuantumCircuit(156)
    physical.compose(
        source,
        qubits=[physical.qubits[index] for index in mapping],
        inplace=True,
    )
    _attach_layout(physical, mapping)
    return physical, tuple(parameters)


def _measured_pairs(circuit):
    return {
        (
            circuit.find_bit(instruction.qubits[0]).index,
            circuit.find_bit(instruction.clbits[0]).index,
        )
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }


@pytest.mark.parametrize("mapping", [KINGSTON_LAYOUT, MARRAKESH_LAYOUT])
def test_logical_qubits_measure_into_same_index_meas_bits(mapping):
    circuit = _attach_layout(QuantumCircuit(156), mapping)

    measured = trainer._append_logical_measurements(circuit, logical_qubits=8)

    assert _measured_pairs(measured) == {
        (physical, logical) for logical, physical in enumerate(mapping)
    }
    assert measured.num_clbits == 8
    assert len(measured.cregs) == 1
    assert measured.cregs[0].name == "meas"
    assert measured.cregs[0].size == 8
    assert circuit.num_clbits == 0


def test_q8_circuit_measures_only_the_eight_selected_physical_qubits():
    measured = trainer._append_logical_measurements(
        _attach_layout(QuantumCircuit(156), KINGSTON_LAYOUT), logical_qubits=8
    )

    assert measured.num_qubits == 156
    assert measured.num_clbits == 8
    assert len(_measured_pairs(measured)) == 8
    assert {physical for physical, _ in _measured_pairs(measured)} == set(
        KINGSTON_LAYOUT
    )


def test_layout_must_exist_and_match_q8_positions():
    circuit = QuantumCircuit(156)
    with pytest.raises(ValueError, match="no valid final transpiler layout"):
        trainer._append_logical_measurements(circuit, logical_qubits=8)

    invalid_layouts = [
        ([0, 1, 2, 3, 4, 5, 6], "7 logical positions"),
        ([0, 1, 2, 3, 4, 5, 6, 6], "duplicate"),
        ([0, 1, 2, 3, 4, 5, 6, 156], "outside the circuit"),
    ]
    for positions, message in invalid_layouts:
        circuit = QuantumCircuit(156)
        circuit._layout = SimpleNamespace(
            final_index_layout=lambda *, filter_ancillas: positions
        )
        with pytest.raises(ValueError, match=message):
            trainer._append_logical_measurements(circuit, logical_qubits=8)


def test_measurement_helper_rejects_existing_classical_bits_or_measurements():
    circuit = _attach_layout(QuantumCircuit(156), KINGSTON_LAYOUT)
    circuit.measure_all()

    with pytest.raises(ValueError, match="classical bits or registers"):
        trainer._append_logical_measurements(circuit, logical_qubits=8)


def test_bitarray_counts_preserve_qiskit_little_endian_logical_order():
    measurement = BitArray.from_samples(
        ["00000001", "00000100"], num_bits=8
    )
    counts = measurement.get_counts()

    assert counts == {"00000001": 1, "00000100": 1}
    np.testing.assert_array_equal(
        trainer._qubit_marginal_probs(counts, n_qubits=8),
        np.array([0.5, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )


def _runtime_result(registers):
    return SimpleNamespace(data=DataBin(**registers))


def test_runtime_result_rejects_non_eight_bit_meas_registers():
    valid = _runtime_result(
        {"meas": BitArray.from_samples(["00000001", "00000000"], num_bits=8)}
    )
    assert trainer._extract_runtime_counts(valid, 2, 8, 0) == {
        "00000001": 1,
        "00000000": 1,
    }

    wrong_register = _runtime_result(
        {"readout": BitArray.from_samples(["00000000"], num_bits=8)}
    )
    with pytest.raises(RuntimeError, match="only the 'meas' register"):
        trainer._extract_runtime_counts(wrong_register, 1, 8, 0)

    for bitstring in ("0000000", "000000000"):
        wrong_width = _runtime_result(
            {"meas": BitArray.from_samples([bitstring], num_bits=len(bitstring))}
        )
        with pytest.raises(RuntimeError, match="bits; expected 8"):
            trainer._extract_runtime_counts(wrong_width, 1, 8, 0)

    extra_register = _runtime_result(
        {
            "meas": BitArray.from_samples(["00000000"], num_bits=8),
            "extra": BitArray.from_samples(["0"], num_bits=1),
        }
    )
    with pytest.raises(RuntimeError, match="only the 'meas' register"):
        trainer._extract_runtime_counts(extra_register, 1, 8, 0)


def test_runtime_result_rejects_malformed_count_width_and_shot_mismatch():
    malformed = SimpleNamespace(
        data=SimpleNamespace(
            keys=lambda: ("meas",),
            meas=SimpleNamespace(
                num_bits=8,
                num_shots=1,
                get_counts=lambda: {"0000000": 1},
            ),
        )
    )
    with pytest.raises(RuntimeError, match="has a 7-bit count"):
        trainer._extract_runtime_counts(malformed, 1, 8, 0)

    valid_width_wrong_shots = _runtime_result(
        {"meas": BitArray.from_samples(["00000000"], num_bits=8)}
    )
    with pytest.raises(RuntimeError, match="has 1 shots; expected 2"):
        trainer._extract_runtime_counts(valid_width_wrong_shots, 2, 8, 0)


def test_spsa_and_validation_share_measurement_and_result_guards_without_execution():
    circuit, x_params = _physical_parameterized_circuit(KINGSTON_LAYOUT)
    samples = np.full((1, 8), 0.25)
    weights = np.array([])

    spsa_pubs = trainer._make_runtime_pubs(
        circuit, x_params, (), samples, weights, logical_qubits=8
    )
    validation_pubs = trainer._make_runtime_pubs(
        circuit,
        x_params,
        (),
        samples,
        weights,
        logical_qubits=8,
        scale_factor=3,
    )
    for pubs in (spsa_pubs, validation_pubs):
        measured = pubs[0][0]
        assert measured.num_clbits == 8
        assert measured.cregs[0].name == "meas"
        assert _measured_pairs(measured) == {
            (physical, logical)
            for logical, physical in enumerate(KINGSTON_LAYOUT)
        }

    optimization_source = inspect.getsource(trainer._make_vqc_loss_fn)
    fine_tune_source = inspect.getsource(
        trainer.QiskitVQCTrainer.fine_tune_on_hardware
    )
    validation_source = inspect.getsource(
        trainer.QiskitVQCTrainer._evaluate_on_ibm_split
    )
    assert "_make_runtime_pubs(" in optimization_source
    assert "_extract_runtime_counts(" in optimization_source
    assert "_make_vqc_loss_fn(" in fine_tune_source
    assert "remote_hardware=True" in fine_tune_source
    assert "_make_runtime_pubs(" in validation_source
    assert "_extract_runtime_counts(" in validation_source
    assert ".measure_all(" not in validation_source


def test_hardware_loss_transpiles_unmeasured_circuit_before_mapping(monkeypatch):
    import qiskit

    logical = QuantumCircuit(8)
    x_params = ParameterVector("x", 8)
    ansatz_params = ParameterVector("theta", 1)
    for index, parameter in enumerate(x_params):
        logical.ry(parameter, index)
    logical.rz(ansatz_params[0], 0)
    captured = {}
    backend = SimpleNamespace(name="mock-backend")

    def fake_transpile(circuit, **kwargs):
        captured["input"] = circuit
        captured["kwargs"] = kwargs
        physical = QuantumCircuit(156)
        physical.compose(
            circuit,
            qubits=[physical.qubits[index] for index in KINGSTON_LAYOUT],
            inplace=True,
        )
        return _attach_layout(physical, KINGSTON_LAYOUT)

    monkeypatch.setattr(
        trainer,
        "_build_feature_map_and_ansatz",
        lambda *args, **kwargs: (
            logical,
            tuple(x_params),
            tuple(ansatz_params),
        ),
    )
    monkeypatch.setattr(qiskit, "transpile", fake_transpile)

    loss_fn = trainer._make_vqc_loss_fn(
        X_train=np.zeros((2, 8)),
        y_train=np.array([0, 1]),
        n_qubits=8,
        n_features=8,
        backend_sampler=object(),
        ibm_backend=backend,
        remote_hardware=True,
        sampler_is_remote=True,
        initial_layout=KINGSTON_LAYOUT,
        input_preprocessing="identity",
    )

    assert captured["input"].num_clbits == 0
    assert not any(
        instruction.operation.name == "measure"
        for instruction in captured["input"].data
    )
    assert captured["kwargs"]["initial_layout"] == KINGSTON_LAYOUT
    assert loss_fn is not None


def test_remote_sampler_without_backend_is_rejected_before_circuit_build(monkeypatch):
    def unexpected_build(*args, **kwargs):
        pytest.fail("the circuit must not be built without a remote target")

    monkeypatch.setattr(trainer, "_build_feature_map_and_ansatz", unexpected_build)

    with pytest.raises(ValueError, match="explicit backend target"):
        trainer._make_vqc_loss_fn(
            X_train=np.zeros((2, 8)),
            y_train=np.array([0, 1]),
            n_qubits=8,
            n_features=8,
            backend_sampler=object(),
            remote_hardware=True,
            sampler_is_remote=True,
            initial_layout=list(range(8)),
        )


def test_local_sampler_without_target_keeps_strict_eight_bit_results():
    class FakeJob:
        def __init__(self, pubs, shots, width):
            self.pubs = pubs
            self.shots = shots
            self.width = width

        def result(self):
            sample = "0" * self.width
            return [
                SimpleNamespace(
                    data=DataBin(
                        meas=BitArray.from_samples(
                            [sample] * self.shots, num_bits=self.width
                        )
                    )
                )
                for _ in self.pubs
            ]

    class FakeSampler:
        def __init__(self, result_width):
            self.result_width = result_width
            self.pubs = []

        def run(self, pubs, shots):
            self.pubs = pubs
            return FakeJob(pubs, shots, self.result_width)

    sampler = FakeSampler(result_width=8)
    loss_fn = trainer._make_vqc_loss_fn(
        X_train=np.zeros((2, 8)),
        y_train=np.array([0, 1]),
        n_qubits=8,
        n_features=8,
        shots=2,
        backend_sampler=sampler,
        sampler_is_remote=False,
        batch_size_local=2,
        feature_map_reps=1,
        ansatz_reps=1,
        readout_hidden_size=2,
        input_preprocessing="identity",
    )
    n_readout = trainer._n_readout_params(8, 2, loss_fn.hidden_size)
    theta = np.zeros(loss_fn.n_ansatz_params + n_readout)

    assert np.isfinite(loss_fn.evaluate_batch(theta, np.array([0, 1])))
    assert all(circuit.num_clbits == 8 for circuit, _ in sampler.pubs)
    assert all(circuit.cregs[0].name == "meas" for circuit, _ in sampler.pubs)

    malformed_sampler = FakeSampler(result_width=7)
    malformed_loss = trainer._make_vqc_loss_fn(
        X_train=np.zeros((2, 8)),
        y_train=np.array([0, 1]),
        n_qubits=8,
        n_features=8,
        shots=2,
        backend_sampler=malformed_sampler,
        sampler_is_remote=False,
        batch_size_local=2,
        feature_map_reps=1,
        ansatz_reps=1,
        readout_hidden_size=2,
        input_preprocessing="identity",
    )
    malformed_theta = np.zeros(
        malformed_loss.n_ansatz_params
        + trainer._n_readout_params(8, 2, malformed_loss.hidden_size)
    )
    with pytest.raises(RuntimeError, match="expected 8"):
        malformed_loss.evaluate_batch(malformed_theta, np.array([0, 1]))
