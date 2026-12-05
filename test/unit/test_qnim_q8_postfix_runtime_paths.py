import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives.containers import BitArray, DataBin
from qiskit.transpiler import Layout, TranspileLayout

from src.infrastructure import qiskit_vqc_trainer as trainer
from src.infrastructure import qnim_ibm_qpu_pilot as pilot


LAYOUT = [3, 4, 5, 6, 7, 8, 9, 10]


class _FakeBackend:
    name = "ibm_marrakesh"
    num_qubits = 156

    class _CouplingMap:
        @staticmethod
        def get_edges():
            return [(index, index + 1) for index in range(3, 10)]

    coupling_map = _CouplingMap()


class _FakeJob:
    def __init__(self, pubs, shots):
        self._pubs = pubs
        self._shots = shots

    def job_id(self):
        return "fake-job"

    def result(self):
        result = SimpleNamespace(
            data=DataBin(
                meas=BitArray.from_samples(
                    ["0" * 8] * self._shots, num_bits=8
                )
            )
        )
        return [result for _ in self._pubs]


class _FakeSampler:
    def __init__(self):
        self.pubs = []
        self.shots = []

    def run(self, pubs, shots):
        self.pubs.append(pubs)
        self.shots.append(shots)
        return _FakeJob(pubs, shots)


def _attach_layout(circuit):
    source = QuantumCircuit(8)
    circuit._layout = TranspileLayout(
        initial_layout=Layout(
            {source.qubits[index]: physical for index, physical in enumerate(LAYOUT)}
        ),
        input_qubit_mapping={qubit: index for index, qubit in enumerate(source.qubits)},
        final_layout=None,
        _input_qubit_count=8,
        _output_qubit_list=circuit.qubits,
    )
    return circuit


def _measured_pairs(circuit):
    return {
        (
            circuit.find_bit(instruction.qubits[0]).index,
            circuit.find_bit(instruction.clbits[0]).index,
        )
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }


def exercise_runtime_paths(backend, compiled, combined, x_params, ansatz_params):
    """Run all pilot callbacks with a fake sampler and a supplied local target."""
    fake_durable_samplers = []

    class FakeDurableSampler:
        def __init__(self, sampler, store, metadata):
            self.sampler = sampler
            self.context = None
            self.pubs = []
            self.roles = []
            fake_durable_samplers.append(self)

        def set_execution_context(self, context):
            self.context = context

        def update_last_record(self, updates):
            return None

        def run(self, pubs, *, shots):
            self.pubs.append(pubs)
            self.roles.append(self.context)
            return self.sampler.run(pubs, shots=shots)

    class FakeRuntimeService:
        def __init__(self, channel, token):
            assert token == "fake-token"

        def backend(self, name):
            assert name == backend.name
            return backend

    class FakeSamplerV2:
        def __init__(self, mode):
            assert mode is backend
            self.sampler = _FakeSampler()

        def run(self, pubs, *, shots):
            return self.sampler.run(pubs, shots=shots)

    runtime = ModuleType("qiskit_ibm_runtime")
    runtime.QiskitRuntimeService = FakeRuntimeService
    runtime.SamplerV2 = FakeSamplerV2
    runtime._fake_samplers = fake_durable_samplers
    transpile_calls = []

    def fake_transpile(*args, **kwargs):
        transpile_calls.append(kwargs)
        return compiled.copy()

    X = np.linspace(0.0, 0.5, 16, dtype=float).reshape(2, 8)
    y = np.array([0, 1], dtype=int)
    n_ansatz = len(ansatz_params)
    n_readout = trainer._n_readout_params(8, 2, 2)
    weights = np.zeros(n_ansatz + n_readout)
    metadata = {"run_id": "controlled-test", "experiment_id": "CONTROLLED_TEST"}

    with (
        patch.object(
            trainer,
            "_build_feature_map_and_ansatz",
            return_value=(combined, x_params, ansatz_params),
        ),
        patch("qiskit.transpile", side_effect=fake_transpile),
        patch.object(pilot, "DurableSampler", FakeDurableSampler),
        patch.object(pilot, "validate_pilot_job_context", return_value=None),
        patch.dict(sys.modules, {"qiskit_ibm_runtime": runtime}),
    ):
        model = trainer.QiskitVQCTrainer(
            mode="ibm",
            token="fake-token",
            backend_name=backend.name,
            n_hw_validation=2,
            shots_validation=2,
            hardware_shots=2,
            hardware_batch_size=2,
            reference_shots=2,
            readout_hidden_size=2,
        )
        model.fine_tune_on_hardware(
            initial_weights=weights,
            X_train=X,
            y_train=y,
            n_qubits=8,
            n_features=8,
            steps=1,
            batch_size=2,
            shots=2,
            reference_every=1,
            reference_indices=np.array([0, 1]),
            physical_layout=LAYOUT,
            job_record_store=object(),
            job_record_metadata=metadata,
        )

        local_sampler = _FakeSampler()
        warm_start_loss = trainer._make_vqc_loss_fn(
            X_train=X,
            y_train=y,
            n_qubits=8,
            n_features=8,
            shots=2,
            backend_sampler=local_sampler,
            sampler_is_remote=False,
            ibm_backend=backend,
            feature_map_reps=2,
            ansatz_reps=2,
            readout_hidden_size=2,
            input_preprocessing="identity",
        )
        warm_start_loss.warm_start_readout(np.zeros(n_ansatz), max_samples=2)

        validation_results = []
        for use_zne in (False, True):
            validation_results.append(
                model._evaluate_on_ibm_split(
                    weights=weights,
                    X_train=X,
                    X_eval=X,
                    y_eval=y,
                    n_classes=2,
                    n_qubits=8,
                    n_features=8,
                    use_zne=use_zne,
                    split_name="validation",
                    physical_layout=LAYOUT,
                    job_record_store=object(),
                    job_record_metadata=metadata,
                )
            )

    expected_mapping = list(compiled.layout.final_index_layout(filter_ancillas=True))
    expected_pairs = {
        (physical, logical) for logical, physical in enumerate(expected_mapping)
    }
    all_pubs = [pubs for sampler in fake_durable_samplers for pubs in sampler.pubs]
    all_pubs.extend(local_sampler.pubs)
    for pubs in all_pubs:
        for circuit, _ in pubs:
            assert circuit.num_qubits == compiled.num_qubits
            assert circuit.num_clbits == 8
            assert len(circuit.cregs) == 1
            assert circuit.cregs[0].name == "meas"
            assert _measured_pairs(circuit) == expected_pairs

    roles = [
        context["optimizer_state"]["evaluation_role"]
        for context in fake_durable_samplers[0].roles
    ]
    assert roles == ["spsa_plus", "spsa_minus", "fixed_reference"]
    assert len(local_sampler.pubs) == 1
    assert len(fake_durable_samplers[1].pubs[0]) == 2
    assert len(fake_durable_samplers[2].pubs[0]) == 6
    assert len(validation_results) == 2
    target_transpiles = [
        options for options in transpile_calls if options.get("backend") is backend
    ]
    assert len(target_transpiles) >= 3
    assert all(
        options.get("optimization_level") == 1
        and options.get("seed_transpiler") == 42
        for options in target_transpiles
    )
    return {
        "spsa_roles": roles,
        "warm_start_runs": len(local_sampler.pubs),
        "validation_pubs_without_zne": len(fake_durable_samplers[1].pubs[0]),
        "validation_pubs_with_zne": len(fake_durable_samplers[2].pubs[0]),
        "runtime_jobs_submitted": 0,
    }


def test_spsa_warm_start_and_validation_use_fake_runtime_results():
    combined, x_params, ansatz_params = trainer._build_feature_map_and_ansatz(
        8, n_features=8, feature_map_reps=2, ansatz_reps=2, entanglement="linear"
    )
    physical = QuantumCircuit(156)
    physical.compose(
        combined,
        qubits=[physical.qubits[index] for index in LAYOUT],
        inplace=True,
    )
    compiled = _attach_layout(physical)

    result = exercise_runtime_paths(
        _FakeBackend(), compiled, combined, x_params, ansatz_params
    )

    assert result == {
        "spsa_roles": ["spsa_plus", "spsa_minus", "fixed_reference"],
        "warm_start_runs": 1,
        "validation_pubs_without_zne": 2,
        "validation_pubs_with_zne": 6,
        "runtime_jobs_submitted": 0,
    }
