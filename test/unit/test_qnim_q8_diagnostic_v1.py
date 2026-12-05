import numpy as np

from scripts.diagnose_qnim_q8_hw_v1 import (
    _bootstrap_indices,
    _decoder_self_check,
    _separation_score,
)


def test_decoder_bit_order_matches_q0_rightmost_convention():
    assert _decoder_self_check()["passed"]


def test_stratified_bootstrap_preserves_equal_class_support():
    labels = np.repeat(np.arange(13), 5)

    samples = _bootstrap_indices(labels, replicates=20, seed=7)

    assert samples.shape == (20, 65)
    for sample in samples:
        np.testing.assert_array_equal(
            np.bincount(labels[sample], minlength=13), np.full(13, 5)
        )


def test_separation_score_is_positive_for_class_signal():
    labels = np.repeat(np.arange(13), 2)
    within_class_variation = np.tile([0.0, 1.0], 13)
    features = np.column_stack((labels.astype(float), within_class_variation))

    result = _separation_score(features, labels)

    assert result["between_within_ratio"] > 0
    assert result["between_fraction"] > 0
