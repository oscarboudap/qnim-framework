import numpy as np

from scripts.train_qnim_q8_hw_v1 import _select_validation_rows, _transform


def test_validation_selection_is_reproducible_and_stratified():
    labels = np.repeat(np.arange(13), 50)

    first = _select_validation_rows(labels)
    second = _select_validation_rows(labels)

    assert np.array_equal(first, second)
    assert first.shape == (65,)
    np.testing.assert_array_equal(np.bincount(labels[first], minlength=13), [5] * 13)


def test_saved_preprocessing_transform_matches_explicit_formula():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    pca_mean = np.array([1.0, 1.0])
    components = np.array([[1.0, 0.0], [0.0, 1.0]])
    scaler_mean = np.array([1.0, 2.0])
    scaler_scale = np.array([2.0, 4.0])

    scaled, angles = _transform(X, pca_mean, components, scaler_mean, scaler_scale)

    expected_scaled = (X - pca_mean) @ components.T
    expected_scaled = (expected_scaled - scaler_mean) / scaler_scale
    np.testing.assert_array_equal(scaled, expected_scaled)
    np.testing.assert_array_equal(angles, np.pi * np.tanh(expected_scaled / 2.0))
