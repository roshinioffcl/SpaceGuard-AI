
import numpy as np


def calculate_thresholds(
    validation_signals,
    percentile=99
):
    """
    Calculate one threshold per feature
    using validation signals.

    validation_signals:
        Shape (timesteps, features)
    """

    signals = np.asarray(
        validation_signals,
        dtype=np.float64
    )

    if signals.ndim != 2:
        raise ValueError(
            "Signals must be a 2D array"
        )

    if not 0 < percentile < 100:
        raise ValueError(
            "Percentile must be between 0 and 100"
        )

    thresholds = np.nanpercentile(
        signals,
        percentile,
        axis=0
    )

    # Avoid division by zero during normalization.
    # A zero threshold means the validation data
    # provides no useful positive scale for this feature.
    valid_features = thresholds > 1e-12

    return thresholds, valid_features


def normalize_signals(
    signals,
    thresholds
):
    """
    Normalize each feature using its threshold.
    """

    signals = np.asarray(
        signals,
        dtype=np.float64
    )

    thresholds = np.asarray(
        thresholds,
        dtype=np.float64
    )

    if signals.ndim != 2:
        raise ValueError(
            "Signals must be a 2D array"
        )

    if signals.shape[1] != len(thresholds):
        raise ValueError(
            "Feature count mismatch"
        )

    normalized = np.full_like(
        signals,
        np.nan
    )

    valid_features = thresholds > 1e-12

    normalized[:, valid_features] = (
        signals[:, valid_features]
        / thresholds[valid_features]
    )

    return normalized, valid_features
