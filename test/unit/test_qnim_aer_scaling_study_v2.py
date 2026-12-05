import numpy as np
import pytest

from scripts.run_qnim_aer_scaling_study_v2 import (
    HEAD_SIZES,
    SCALE_SIZES,
    _pauli_features,
    build_reupload_circuit,
    estimate_profile,
    hidden_size_for_qubits,
    mlp_parameter_count,
    readout_feature_count,
    _summary,
)


def test_scaling_grid_and_reupload_parameter_count():
    assert SCALE_SIZES == (8, 12, 16, 20, 24, 32)
    for n_qubits in SCALE_SIZES:
        _, inputs, weights = build_reupload_circuit(n_qubits)
        assert len(inputs) == n_qubits
        assert len(weights) == 6 * n_qubits


def test_local_pauli_readout_includes_single_and_neighbor_correlations():
    features = _pauli_features({"00": 3, "11": 1}, n_qubits=2)

    np.testing.assert_allclose(features, [0.5, 0.5, 1.0])
    assert readout_feature_count(2) == 9


def test_hidden_readout_capacity_is_roughly_matched():
    capacities = [
        mlp_parameter_count(readout_feature_count(q), 13, {8: 6, 12: 4, 16: 3, 20: 3, 24: 2, 32: 2}[q])
        for q in SCALE_SIZES
    ]

    assert capacities == [367, 345, 334, 406, 323, 419]


def test_integer_sweep_extends_existing_circuit_and_readout_schedule():
    assert {
        n_qubits: hidden_size_for_qubits(n_qubits)
        for n_qubits in SCALE_SIZES
    } == HEAD_SIZES
    for n_qubits in range(8, 17):
        _, inputs, weights = build_reupload_circuit(n_qubits)
        assert len(inputs) == n_qubits
        assert len(weights) == 6 * n_qubits
        assert hidden_size_for_qubits(n_qubits) == (48 + n_qubits - 1) // n_qubits

    with pytest.raises(ValueError):
        build_reupload_circuit(7)
    with pytest.raises(ValueError):
        hidden_size_for_qubits(33)


def test_profile_estimates_are_deterministic_and_cover_readout_bases():
    screen = estimate_profile("screen")
    full = estimate_profile("full")

    assert screen["total_local_circuit_executions"] == 142560
    assert screen["total_simulated_shots"] == 18247680
    assert screen["logical_pubs_if_batched_by_basis"] == 5508
    assert full["total_local_circuit_executions"] == 1245600
    assert full["total_simulated_shots"] == 318873600
    assert full["logical_pubs_if_batched_by_basis"] == 36180
    assert screen["readout_bases_per_example"] == 3


def test_partial_summary_with_one_completed_seed_remains_json_finite():
    summary = _summary(
        [
            {
                "name": "Q8_PCA8",
                "seed": 42,
                "validation": {
                    "balanced_accuracy": 0.1,
                    "macro_f1": 0.08,
                    "cross_entropy": 2.5,
                },
            }
        ]
    )

    assert summary["Q8_PCA8"]["balanced_accuracy"] == {
        "mean": 0.1,
        "std": 0.0,
    }
