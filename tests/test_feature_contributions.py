
import numpy as np
import pytest

from src.detection.feature_contributions import (
    analyze_feature_contributions,
)


def test_identifies_dominant_feature():
    mean_scores = np.array([
        [1.0, 3.0, 2.0],
        [4.0, 2.0, 1.0],
    ])

    std_scores = np.array([
        [2.0, 1.0, 1.0],
        [1.0, 3.0, 2.0],
    ])

    result = analyze_feature_contributions(
        mean_scores,
        std_scores,
    )

    np.testing.assert_array_equal(
        result["dominant_features"],
        [1, 0],
    )

    np.testing.assert_allclose(
        result["anomaly_scores"],
        [3.0, 4.0],
    )


def test_identifies_dominant_signal():
    mean_scores = np.array([
        [4.0, 1.0],
    ])

    std_scores = np.array([
        [2.0, 3.0],
    ])

    result = analyze_feature_contributions(
        mean_scores,
        std_scores,
    )

    assert result["dominant_signals"][0] == "mean_change"


def test_counts_contributing_features():
    mean_scores = np.array([
        [1.5, 0.5, 2.0],
    ])

    std_scores = np.array([
        [0.5, 1.2, 0.8],
    ])

    result = analyze_feature_contributions(
        mean_scores,
        std_scores,
    )

    assert result["contributing_features"][0] == 3


def test_handles_all_invalid_rows():
    mean_scores = np.array([
        [np.nan, np.nan],
    ])

    std_scores = np.array([
        [np.nan, np.nan],
    ])

    result = analyze_feature_contributions(
        mean_scores,
        std_scores,
    )

    assert np.isnan(result["anomaly_scores"][0])
    assert result["dominant_features"][0] == -1
    assert result["dominant_signals"][0] == "none"


def test_rejects_mismatched_shapes():
    mean_scores = np.ones((5, 3))
    std_scores = np.ones((5, 2))

    with pytest.raises(ValueError):
        analyze_feature_contributions(
            mean_scores,
            std_scores,
        )


def test_rejects_non_2d_input():
    mean_scores = np.ones(5)
    std_scores = np.ones(5)

    with pytest.raises(ValueError):
        analyze_feature_contributions(
            mean_scores,
            std_scores,
        )
