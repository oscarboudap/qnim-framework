import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.infrastructure.mbrun.convex_head import ConvexHead, fit_convex_head
from src.infrastructure.mbrun.exact_features import (
    exact_features,
    finite_shot_features,
)
from src.infrastructure.mbrun.evaluation_stats import paired_bootstrap_difference
from src.infrastructure.mbrun.mbrun_circuit import build_mbrun_circuit
from src.infrastructure.mbrun.pilot_circuit import build_pilot_circuit
from src.infrastructure.mbrun.pilot_trainer import train_pilot_circuit
from src.infrastructure.mbrun.observables import (
    counts_to_features,
    feature_operators,
    feature_names,
)
from src.infrastructure.mbrun.profiled_trainer import parameter_shift_gradient
from src.infrastructure.mbrun.scaling_spec import MBRunSpec
from src.infrastructure.mbrun import profiled_trainer
from src.infrastructure.mbrun import pilot_trainer
from scripts import run_mbrun_optimizer_pilot as optimizer_pilot
from scripts import prepare_mbrun_ibm_pilot as ibm_pilot


def test_hardware_preparation_resolves_optimizer_pilot_directory(tmp_path, monkeypatch):
    root = tmp_path / "results" / "hardware_research" / "mbrun"
    run_dir = root / "optimizer_pilots" / "pilot-1"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").touch()
    (run_dir / "results.json").touch()
    monkeypatch.setattr(ibm_pilot, "ROOT", tmp_path)

    assert ibm_pilot._resolve_run_dir("pilot-1") == run_dir


def test_hardware_preparation_rejects_ambiguous_run_id(tmp_path, monkeypatch):
    root = tmp_path / "results" / "hardware_research" / "mbrun"
    for location in ("runs", "optimizer_pilots"):
        run_dir = root / location / "pilot-1"
        run_dir.mkdir(parents=True)
        (run_dir / "manifest.json").touch()
        (run_dir / "results.json").touch()
    monkeypatch.setattr(ibm_pilot, "ROOT", tmp_path)

    with pytest.raises(RuntimeError, match="multiple locations"):
        ibm_pilot._resolve_run_dir("pilot-1")


def test_hardware_features_use_nested_memory_prefixes():
    measured = QuantumCircuit(1, 1)
    measured.measure(0, 0)
    result = AerSimulator().run(
        [measured, measured, measured],
        shots=8,
        memory=True,
        seed_simulator=7,
    ).result()

    features = ibm_pilot._features_from_memory_result(
        result, n_examples=1, n_qubits=1, shots=4
    )

    np.testing.assert_array_equal(features, [[1.0, 1.0, 1.0]])


@pytest.mark.parametrize(
    ("n_qubits", "expected_cz"),
    ((8, 14), (16, 30), (24, 46)),
)
def test_scaling_spec_and_brickwork_shape(n_qubits, expected_cz):
    spec = MBRunSpec(n_qubits)
    built = build_mbrun_circuit(spec)

    assert spec.depth == 4
    assert len(built.quantum_parameters) == 8 * n_qubits
    assert built.state_circuit.count_ops()["cz"] == expected_cz
    assert built.state_circuit.depth() == 20
    assert tuple(built.measured_circuits) == ("X", "Y", "Z")
    assert built.measured_circuits["X"].count_ops()["h"] == n_qubits
    assert built.measured_circuits["Y"].count_ops()["sdg"] == n_qubits
    assert built.measured_circuits["Y"].count_ops()["h"] == n_qubits


def test_neighbor_readout_order_and_qiskit_endianness():
    counts = {
        "X": {"10": 3},
        "Y": {"10": 3},
        "Z": {"10": 3},
    }

    features = counts_to_features(counts, 2, expected_shots=3)

    np.testing.assert_array_equal(features, [1, -1, -1] * 3)
    assert feature_names(2) == (
        "X0",
        "X1",
        "X0-1",
        "Y0",
        "Y1",
        "Y0-1",
        "Z0",
        "Z1",
        "Z0-1",
    )
    with pytest.raises(ValueError, match="expected"):
        counts_to_features(counts, 2, expected_shots=4)


def test_exact_aer_features_support_parameter_rows():
    built = build_mbrun_circuit(MBRunSpec(8))
    backend = AerSimulator(method="matrix_product_state")
    inputs = np.zeros((2, 8))
    parameters = np.zeros((2, len(built.quantum_parameters)))

    features = exact_features(backend, built, inputs, parameters, batch_size=2)

    assert features.shape == (2, 45)
    np.testing.assert_allclose(features[:, :15], 0.0, atol=1e-12)
    np.testing.assert_allclose(features[:, 15:30], 0.0, atol=1e-12)
    np.testing.assert_allclose(features[:, 30:], 1.0, atol=1e-12)

    sampled = finite_shot_features(
        backend,
        built,
        inputs[:1],
        np.zeros(len(built.quantum_parameters)),
        shots=32,
        simulator_seed=19,
    )
    assert sampled.shape == (1, 45)
    assert np.isfinite(sampled).all()
    np.testing.assert_allclose(sampled[0, 30:], 1.0, atol=1e-12)


def test_exact_feature_order_matches_independent_statevector_observables():
    built = build_mbrun_circuit(MBRunSpec(8))
    backend = AerSimulator(method="matrix_product_state")
    inputs = np.linspace(-0.3, 0.3, 8)
    parameters = np.linspace(-0.2, 0.2, len(built.quantum_parameters))
    bindings = dict(zip(built.input_parameters, inputs))
    bindings.update(zip(built.quantum_parameters, parameters))
    state_circuit = built.state_circuit.assign_parameters(bindings)
    state = Statevector.from_instruction(state_circuit)

    actual = exact_features(
        backend, built, inputs[np.newaxis, :], parameters
    )[0]
    expected = np.asarray(
        [
            float(np.real(state.expectation_value(operator)))
            for operator in feature_operators(8)
        ]
    )

    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_binary_convex_head_feature_gradient_is_finite():
    features = np.array([[-1.0, 0.5], [-0.5, 1.0], [0.5, -0.5], [1.0, -1.0]])
    labels = np.array([0, 0, 1, 1])
    head = fit_convex_head(features, labels)

    loss, gradient = head.loss_gradient_features(features, labels)

    assert np.isfinite(loss)
    assert gradient.shape == features.shape
    assert np.isfinite(gradient).all()


def test_paired_bootstrap_is_reproducible_and_stratified():
    labels = np.array([0, 0, 1, 1])
    probabilities_a = np.array(
        [[0.9, 0.1], [0.8, 0.2], [0.8, 0.2], [0.2, 0.8]]
    )
    probabilities_b = np.array(
        [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]
    )

    first = paired_bootstrap_difference(
        labels, probabilities_a, probabilities_b, n_resamples=20, seed=3
    )
    second = paired_bootstrap_difference(
        labels, probabilities_a, probabilities_b, n_resamples=20, seed=3
    )

    assert first == second
    assert first["mean_difference"] > 0


def test_training_circuit_counter_includes_initial_validation(monkeypatch):
    features = np.array(
        [
            [-1.0, 0.0, 0.5, 0.2, -0.3],
            [-0.5, 0.1, 0.2, 0.1, -0.1],
            [0.5, -0.1, -0.2, -0.1, 0.1],
            [1.0, 0.0, -0.5, -0.2, 0.3],
        ]
    )
    labels = np.array([0, 0, 1, 1])
    head = fit_convex_head(features, labels)
    monkeypatch.setattr(
        profiled_trainer,
        "exact_features",
        lambda backend, built, rows, theta, **kwargs: np.zeros(
            (len(rows), features.shape[1])
        ),
    )
    monkeypatch.setattr(
        profiled_trainer,
        "parameter_shift_gradient",
        lambda backend, built, rows, labels, theta, head, **kwargs: (
            1.0,
            np.zeros_like(theta),
            (2 * len(theta) + 1) * len(rows),
        ),
    )

    result = profiled_trainer.train_profiled(
        backend=None,
        built=None,
        train_X=features,
        train_y=labels,
        validation_X=features[:2],
        validation_y=labels[:2],
        head=head,
        initial_parameters=np.zeros(3),
        optimizer="adam",
        adam_steps=1,
        batch_size=2,
    )

    assert result.circuit_evaluations == 46


def test_parameter_shift_gradient_matches_finite_difference():
    built = build_mbrun_circuit(MBRunSpec(8))
    backend = AerSimulator(method="matrix_product_state")
    inputs = np.zeros((2, 8))
    theta = np.linspace(-0.2, 0.2, len(built.quantum_parameters))
    reference_features = np.vstack(
        (
            np.linspace(-1.0, 1.0, 45),
            np.linspace(1.0, -1.0, 45),
            np.sin(np.linspace(-1.0, 1.0, 45)),
        )
    )
    scaler = StandardScaler().fit(reference_features)
    classifier = LogisticRegression(random_state=7).fit(
        scaler.transform(reference_features), np.array([0, 1, 2])
    )
    head = ConvexHead(scaler, classifier, 1.0)

    _, gradient, _ = parameter_shift_gradient(
        backend, built, inputs[:1], np.array([0]), theta, head
    )
    parameter_index = 0
    epsilon = 1e-5
    plus = theta.copy()
    minus = theta.copy()
    plus[parameter_index] += epsilon
    minus[parameter_index] -= epsilon
    plus_features = exact_features(backend, built, inputs[:1], plus)
    minus_features = exact_features(backend, built, inputs[:1], minus)
    plus_loss, _ = head.loss_gradient_features(plus_features, np.array([0]))
    minus_loss, _ = head.loss_gradient_features(minus_features, np.array([0]))
    finite_difference = (plus_loss - minus_loss) / (2 * epsilon)

    assert np.isfinite(gradient).all()
    assert gradient[parameter_index] == pytest.approx(
        finite_difference, rel=2e-3, abs=2e-5
    )


@pytest.mark.parametrize(
    ("n_qubits", "expected_cz"),
    ((8, 14), (16, 30), (24, 46)),
)
def test_pilot_circuit_keeps_depth_and_activates_only_final_layer(
    n_qubits, expected_cz
):
    built = build_pilot_circuit(MBRunSpec(n_qubits))
    no_cz = build_pilot_circuit(MBRunSpec(n_qubits), include_entanglement=False)

    assert built.state_circuit.depth() == 14
    assert len(built.quantum_parameters) == 2 * n_qubits
    assert built.state_circuit.count_ops()["cz"] == expected_cz
    assert no_cz.state_circuit.count_ops().get("cz", 0) == 0
    assert tuple(built.measured_circuits) == ("X", "Y", "Z")


@pytest.mark.parametrize("optimizer", ("adam", "lbfgs"))
def test_pilot_trainer_updates_parameters_and_records_cost(
    optimizer, monkeypatch
):
    built = build_pilot_circuit(MBRunSpec(8))
    train_X = np.zeros((4, 8))
    train_y = np.array([0, 0, 1, 1])
    validation_X = np.zeros((2, 8))
    validation_y = np.array([0, 1])
    warm_features = np.array(
        [
            [-1.0, 0.2],
            [-0.5, 0.3],
            [0.5, -0.3],
            [1.0, -0.2],
        ]
    )
    head = fit_convex_head(warm_features, train_y)
    monkeypatch.setattr(
        pilot_trainer,
        "exact_features",
        lambda backend, built, rows, theta, **kwargs: np.zeros(
            (len(rows), warm_features.shape[1])
        ),
    )

    def fake_gradient(backend, built, rows, labels, theta, head, **kwargs):
        difference = theta - 0.1
        return (
            float(0.5 * np.dot(difference, difference)),
            difference,
            (2 * len(theta) + 1) * len(rows),
        )

    monkeypatch.setattr(
        pilot_trainer, "parameter_shift_gradient", fake_gradient
    )
    initial = np.zeros(len(built.quantum_parameters))
    result = train_pilot_circuit(
        backend=None,
        built=built,
        train_X=train_X,
        train_y=train_y,
        validation_X=validation_X,
        validation_y=validation_y,
        head=head,
        initial_parameters=initial,
        optimizer=optimizer,
        seed=42,
        adam_steps=2,
        adam_batch_size=2,
        validation_every=1,
        lbfgs_steps=1,
        lbfgs_maxfun=4,
    )

    assert result.circuit_evaluations > len(validation_X)
    assert result.gradient_norms
    assert result.initial_train_loss > 0
    assert np.linalg.norm(result.final_parameters - initial) > 0
    assert result.batch_indices


def test_optimizer_pilot_matches_adam_and_lbfgs_gradient_row_budgets():
    estimate = optimizer_pilot._estimate_circuit_evaluations()
    for q in (8, 16, 24):
        counts = estimate["per_qubit_per_seed"][str(q)]
        assert counts["adam_gradient_circuits"] == counts[
            "lbfgs_gradient_circuits_upper_bound"
        ]
        assert counts["adam_gradient_circuits"] == (
            8 * (2 * (2 * q) + 1) * 52
        )
        assert counts["lbfgs_gradient_circuits_upper_bound"] == (
            4 * (2 * (2 * q) + 1) * 104
        )
