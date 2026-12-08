
import numpy as np


def calculate_anomaly_score(
    normalized_mean_change,
    normalized_std_change
):
    """
    Combine normalized statistical signals
    into one anomaly score per timestep.

    Parameters
    ----------
    normalized_mean_change : ndarray
        Shape: (timesteps, features)

    normalized_std_change : ndarray
        Shape: (timesteps, features)

    Returns
    -------
    anomaly_scores : ndarray
        Shape: (timesteps,)
    """

    mean_scores = np.asarray(
        normalized_mean_change,
        dtype=np.float64
    )

    std_scores = np.asarray(
        normalized_std_change,
        dtype=np.float64
    )

    if mean_scores.shape != std_scores.shape:
        raise ValueError(
            "Mean and standard deviation signals "
            "must have matching shapes"
        )

    if mean_scores.ndim != 2:
        raise ValueError(
            "Signals must be 2D arrays"
        )

    # Combine both signals for every feature.
    combined = np.stack(
        [mean_scores, std_scores],
        axis=0
    )

    # Find the strongest signal across all
    # features and both statistical measurements.
    anomaly_scores = np.nanmax(
        combined,
        axis=(0, 2)
    )

    # Timesteps with no usable feature scores
    # should remain unscored.
    all_invalid = np.all(
        np.isnan(combined),
        axis=(0, 2)
    )

    anomaly_scores[all_invalid] = np.nan

    return anomaly_scores
