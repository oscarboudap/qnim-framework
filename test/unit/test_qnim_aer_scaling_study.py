import numpy as np

from scripts.run_qnim_aer_scaling_study import (
    grouped_train_validation_split,
    hidden_size_for_qubits,
    mlp_parameter_count,
    model_configurations,
)


def test_study_contains_four_joint_scaling_models_and_three_fixed_pca_controls():
    configurations = model_configurations()

    assert [(row["qubits"], row["pca_components"]) for row in configurations] == [
        (8, 8),
        (12, 12),
        (16, 16),
        (20, 20),
        (12, 8),
        (16, 8),
        (20, 8),
    ]


def test_mlp_heads_have_similar_capacity_across_qubit_sizes():
    counts = [
        mlp_parameter_count(2 * qubits - 1, 13, hidden_size_for_qubits(qubits))
        for qubits in (8, 12, 16, 20)
    ]

    assert counts == [361, 346, 373, 384]
    assert max(counts) - min(counts) < 40


def test_internal_split_is_seeded_stratified_and_group_disjoint():
    labels = np.repeat(np.arange(13), 200)
    train, validation = grouped_train_validation_split(labels, seed=42)
    train_again, validation_again = grouped_train_validation_split(labels, seed=42)

    np.testing.assert_array_equal(train, train_again)
    np.testing.assert_array_equal(validation, validation_again)
    assert len(train) == 2080
    assert len(validation) == 520
    assert np.intersect1d(train, validation).size == 0
    assert np.all(np.bincount(labels[validation], minlength=13) == 40)
