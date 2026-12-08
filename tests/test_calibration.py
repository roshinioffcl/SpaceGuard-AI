
import numpy as np
import pytest

from src.detection.calibration import (
    calculate_thresholds,
    normalize_signals,
)


def test_calculate_thresholds():
    signals = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
        [3.0, 6.0],
        [4.0, 8.0],
    ])

    thresholds, valid_features = calculate_thresholds(
        signals,
        percentile=50,
    )

    np.testing.assert_allclose(
        thresholds,
        [2.5, 5.0],
    )

    np.testing.assert_array_equal(
        valid_features,
        [True, True],
    )


def test_normalize_signals():
    signals = np.array([
        [2.0, 4.0],
        [4.0, 8.0],
    ])

    thresholds = np.array([2.0, 4.0])

    normalized, valid_features = normalize_signals(
        signals,
        thresholds,
    )

    np.testing.assert_allclose(
        normalized,
        [[1.0, 1.0], [2.0, 2.0]],
    )

    np.testing.assert_array_equal(
        valid_features,
        [True, True],
    )


def test_zero_threshold_marks_feature_invalid():
    signals = np.array([
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
    ])

    thresholds, valid_features = calculate_thresholds(
        signals,
        percentile=95,
    )

    np.testing.assert_array_equal(
        valid_features,
        [True, False],
    )


def test_invalid_percentile_is_rejected():
    signals = np.ones((10, 2))

    with pytest.raises(ValueError):
        calculate_thresholds(
            signals,
            percentile=100,
        )


def test_mismatched_feature_count_is_rejected():
    signals = np.ones((10, 3))
    thresholds = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        normalize_signals(signals, thresholds)
