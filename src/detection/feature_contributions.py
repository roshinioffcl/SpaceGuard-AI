
import numpy as np


def analyze_feature_contributions(
    normalized_mean_change,
    normalized_std_change
):
    mean_scores = np.asarray(
        normalized_mean_change,
        dtype=np.float64
    )

    std_scores = np.asarray(
        normalized_std_change,
        dtype=np.float64
    )

    if mean_scores.shape != std_scores.shape:
        raise ValueError("Signal shapes must match")

    if mean_scores.ndim != 2:
        raise ValueError("Signals must be 2D arrays")

    timesteps, features = mean_scores.shape

    # Select the stronger of the two signals for each feature.
    feature_scores = np.fmax(mean_scores, std_scores)

    # Identify finite feature scores.
    valid = np.isfinite(feature_scores)

    # Replace invalid values temporarily with negative infinity.
    safe_scores = np.where(
        valid,
        feature_scores,
        -np.inf
    )

    # Highest feature score becomes the timestep anomaly score.
    anomaly_scores = np.max(safe_scores, axis=1)

    # Identify timesteps where every feature is invalid.
    all_invalid = ~np.any(valid, axis=1)

    anomaly_scores[all_invalid] = np.nan

    # Find the feature responsible for each highest score.
    dominant_features = np.argmax(
        safe_scores,
        axis=1
    )

    dominant_features[all_invalid] = -1

    # Identify whether mean change or standard deviation
    # change dominates the selected feature.
    dominant_signals = np.full(
        timesteps,
        "none",
        dtype=object
    )

    rows = np.arange(timesteps)
    valid_rows = ~all_invalid

    selected_features = dominant_features[valid_rows]

    mean_dominates = (
        mean_scores[rows[valid_rows], selected_features]
        >=
        std_scores[rows[valid_rows], selected_features]
    )

    dominant_signals[valid_rows] = np.where(
        mean_dominates,
        "mean_change",
        "std_change"
    )

    # Count features whose normalized score exceeds 1.
    contributing_features = np.sum(
        valid & (feature_scores > 1.0),
        axis=1
    )

    return {
        "anomaly_scores": anomaly_scores,
        "feature_scores": feature_scores,
        "dominant_features": dominant_features,
        "dominant_signals": dominant_signals,
        "contributing_features": contributing_features
    }
