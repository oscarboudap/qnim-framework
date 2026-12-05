import numpy as np

from scripts.run_qnim_q8_readout_recovery_v1 import (
    _paired_difference,
    _stratified_bootstrap_indices,
)


def test_paired_bootstrap_difference_is_zero_for_identical_predictions():
    labels = np.repeat(np.arange(13), 5)
    predictions = labels.copy()
    indices = _stratified_bootstrap_indices(labels, replicates=25, seed=4)

    result = _paired_difference(labels, predictions, predictions, indices)

    assert result["balanced_accuracy"] == 0.0
    assert result["confidence_intervals_95"]["balanced_accuracy"] == [0.0, 0.0]


def test_stratified_bootstrap_keeps_same_support_in_each_resample():
    labels = np.repeat(np.arange(13), 10)

    samples = _stratified_bootstrap_indices(labels, replicates=12, seed=9)

    assert samples.shape == (12, 130)
    for sample in samples:
        np.testing.assert_array_equal(
            np.bincount(labels[sample], minlength=13), np.full(13, 10)
        )
