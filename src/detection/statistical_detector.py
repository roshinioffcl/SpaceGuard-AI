
import numpy as np

from .statistical_signals import calculate_statistical_signals
from .calibration import calculate_thresholds, normalize_signals
from .feature_contributions import analyze_feature_contributions


def detect_anomalies(
    validation_telemetry,
    test_telemetry,
    window_size=30,
    percentile=99
):
    validation_telemetry = np.asarray(
        validation_telemetry, dtype=np.float64
    )
    test_telemetry = np.asarray(
        test_telemetry, dtype=np.float64
    )

    if validation_telemetry.ndim != 2:
        raise ValueError("Validation telemetry must be 2D")

    if test_telemetry.ndim != 2:
        raise ValueError("Test telemetry must be 2D")

    if validation_telemetry.shape[1] != test_telemetry.shape[1]:
        raise ValueError("Feature counts must match")

    if not np.isfinite(validation_telemetry).all():
        raise ValueError("Validation data contains non-finite values")

    if not np.isfinite(test_telemetry).all():
        raise ValueError("Test data contains non-finite values")

    if len(validation_telemetry) < 4 * window_size:
        raise ValueError(
            "Validation telemetry is too short. "
            "Provide at least four times the window size."
        )

    if len(test_telemetry) < 2 * window_size:
        raise ValueError("Test telemetry is too short")

    # 1. Calculate statistical signals.
    validation_signals = calculate_statistical_signals(
        validation_telemetry, window_size
    )

    test_signals = calculate_statistical_signals(
        test_telemetry, window_size
    )

    # 2. Split validation signals chronologically.
    # First half: feature-level threshold calibration.
    # Second half: final combined-score calibration.
    split_index = len(validation_telemetry) // 2

    calibration_mean = validation_signals["mean_change"][:split_index]
    calibration_std = validation_signals["std_change"][:split_index]

    # 3. Learn individual feature thresholds from
    # the first validation segment.
    mean_thresholds, valid_mean_features = calculate_thresholds(
        calibration_mean, percentile
    )

    std_thresholds, valid_std_features = calculate_thresholds(
        calibration_std, percentile
    )

    # 4. Normalize validation signals using those thresholds.
    normalized_validation_mean, _ = normalize_signals(
        validation_signals["mean_change"],
        mean_thresholds
    )

    normalized_validation_std, _ = normalize_signals(
        validation_signals["std_change"],
        std_thresholds
    )

    # 5. Calculate combined validation scores.
    validation_results = analyze_feature_contributions(
        normalized_validation_mean,
        normalized_validation_std
    )

    validation_scores = validation_results["anomaly_scores"]

    # 6. Calibrate the final alert threshold using only
    # the second half of validation.
    final_calibration_scores = validation_scores[split_index:]
    finite_scores = final_calibration_scores[
        np.isfinite(final_calibration_scores)
    ]

    if len(finite_scores) == 0:
        raise ValueError(
            "No valid combined scores available for calibration"
        )

    final_threshold = np.percentile(
        finite_scores, percentile
    )

    # 7. Normalize test signals using the same thresholds.
    normalized_test_mean, _ = normalize_signals(
        test_signals["mean_change"],
        mean_thresholds
    )

    normalized_test_std, _ = normalize_signals(
        test_signals["std_change"],
        std_thresholds
    )

    # 8. Calculate test anomaly scores and explanations.
    contributions = analyze_feature_contributions(
        normalized_test_mean,
        normalized_test_std
    )

    anomaly_scores = contributions["anomaly_scores"]

    # 9. Raise alerts only when the combined score exceeds
    # the final validation-calibrated threshold.
    anomaly_flags = (
        np.isfinite(anomaly_scores) &
        (anomaly_scores > final_threshold)
    )

    return {
        "anomaly_scores": anomaly_scores,
        "anomaly_flags": anomaly_flags,
        "final_threshold": final_threshold,
        "validation_scores": validation_scores,
        "feature_scores": contributions["feature_scores"],
        "dominant_features": contributions["dominant_features"],
        "dominant_signals": contributions["dominant_signals"],
        "contributing_features": contributions["contributing_features"],
        "normalized_mean_change": normalized_test_mean,
        "normalized_std_change": normalized_test_std,
        "mean_thresholds": mean_thresholds,
        "std_thresholds": std_thresholds,
        "valid_mean_features": valid_mean_features,
        "valid_std_features": valid_std_features
    }
