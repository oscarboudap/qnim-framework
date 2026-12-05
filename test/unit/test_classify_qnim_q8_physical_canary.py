import numpy as np

from scripts.classify_qnim_q8_physical_canary import (
    N_CLASSES,
    _binomial_upper_tail,
    _classification_metrics,
    _frozen_readout_logits,
    _jensen_shannon_bits,
    _label_permutation_test,
    _read_count_signs,
    _resample_pub_features,
    _softmax,
)


def test_frozen_readout_forward_pass_applies_logits_then_softmax():
    weights = {
        "trained_coefs_0": np.zeros((45, 6)),
        "trained_intercepts_0": np.zeros(6),
        "trained_coefs_1": np.zeros((6, 13)),
        "trained_intercepts_1": np.arange(13, dtype=np.float64),
    }

    logits = _frozen_readout_logits(np.zeros((2, 45)), weights)
    probabilities = _softmax(logits)

    assert np.array_equal(logits[0], np.arange(N_CLASSES, dtype=np.float64))
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(np.argmax(probabilities, axis=1) == 12)


def test_count_reconstruction_uses_one_shared_bitstring_for_all_features():
    signs = _read_count_signs({"00000000": 127, "00000001": 1})

    assert signs.shape == (128, 15)
    assert signs[0, 0] == 1
    assert signs[-1, 0] == -1
    assert signs[-1, 8] == -1


def test_joint_bootstrap_preserves_shared_feature_sampling():
    shot_signs = np.ones((128, 15), dtype=np.int8)
    shot_signs[:, 0] = np.where(np.arange(128) % 2, -1, 1)
    shot_signs[:, 1] = shot_signs[:, 0]

    sampled = _resample_pub_features(
        shot_signs, np.random.default_rng(42), replicates=32
    )

    assert sampled.shape == (32, 15)
    assert np.array_equal(sampled[:, 0], sampled[:, 1])


def test_label_permutation_uses_fixed_predictions_and_plus_one_correction():
    labels = np.arange(N_CLASSES)
    fixed_predictions = np.zeros(N_CLASSES, dtype=np.int64)

    result = _label_permutation_test(
        labels, fixed_predictions, permutations=1000, seed=7, batch_size=128
    )

    assert result["observed_correct"] == 1
    assert result["exceedances_including_ties"] == 1000
    assert result["plus_one_corrected_p_value"] == 1.0
    assert result["permutations"] == 1000


def test_binomial_uniform_chance_tail_includes_observed_ties():
    assert _binomial_upper_tail(0, 13, 1 / 13) == 1.0
    assert 0.0 < _binomial_upper_tail(2, 13, 1 / 13) < 1.0


def test_confusion_metrics_reflect_one_example_per_class():
    labels = np.arange(N_CLASSES)
    predictions = labels.copy()
    predictions[0] = 1

    metrics, matrix = _classification_metrics(labels, predictions)

    assert metrics["correct"] == 12
    assert metrics["accuracy"] == 12 / 13
    assert metrics["balanced_accuracy"] == 12 / 13
    assert matrix[0, 1] == 1
    assert matrix[0, 0] == 0


def test_js_divergence_is_zero_for_identical_distributions():
    probabilities = np.full(N_CLASSES, 1 / N_CLASSES)

    assert _jensen_shannon_bits(probabilities, probabilities) == 0.0
