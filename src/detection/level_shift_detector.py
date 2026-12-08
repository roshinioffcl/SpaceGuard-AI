
import numpy as np


def calculate_level_shift_scores(
    reference_telemetry,
    target_telemetry,
    window_size=30,
    scale_floor=1e-8
):
    reference = np.asarray(
        reference_telemetry,
        dtype=np.float64
    )

    target = np.asarray(
        target_telemetry,
        dtype=np.float64
    )

    if reference.ndim != 2 or target.ndim != 2:
        raise ValueError("Telemetry must be 2D.")

    if reference.shape[1] != target.shape[1]:
        raise ValueError("Feature counts must match.")

    if len(reference) == 0:
        raise ValueError("Reference data is empty.")

    if len(target) < window_size:
        raise ValueError("Target shorter than window_size.")

    if not np.isfinite(reference).all():
        raise ValueError("Reference contains non-finite values.")

    if not np.isfinite(target).all():
        raise ValueError("Target contains non-finite values.")

    if window_size < 1 or scale_floor <= 0:
        raise ValueError("Invalid parameters.")

    features = reference.shape[1]

    baseline = np.median(reference, axis=0)

    mad = np.median(
        np.abs(reference - baseline),
        axis=0
    )

    robust_scale = 1.4826 * mad

    # Detect binary features using historical data only.
    is_binary = np.array([
        np.all(
            np.isclose(
                np.unique(reference[:, feature]),
                [0, 1],
                atol=1e-8
            )
        )
        if len(np.unique(reference[:, feature])) == 2
        else np.all(
            np.isclose(
                np.unique(reference[:, feature]),
                0,
                atol=1e-8
            )
        ) or np.all(
            np.isclose(
                np.unique(reference[:, feature]),
                1,
                atol=1e-8
            )
        )
        for feature in range(features)
    ])

    # Efficient rolling means.
    cumulative = np.vstack([
        np.zeros((1, features)),
        np.cumsum(target, axis=0)
    ])

    rolling_means = (
        cumulative[window_size:]
        - cumulative[:-window_size]
    ) / window_size

    scores = np.zeros_like(rolling_means)

    for feature in range(features):

        if is_binary[feature]:

            # Binary feature:
            # Measure change in activation frequency.
            historical_rate = np.mean(
                reference[:, feature]
            )

            scores[:, feature] = np.abs(
                rolling_means[:, feature]
                - historical_rate
            )

        else:

            # Continuous feature:
            # Measure robustly standardized level deviation.
            scale = robust_scale[feature]

            deviation = np.abs(
                rolling_means[:, feature]
                - baseline[feature]
            )

            if scale > scale_floor:
                scores[:, feature] = deviation / scale
            else:
                # Constant historical continuous feature.
                # Keep the raw deviation; do not invent a scale.
                scores[:, feature] = deviation

    return {
        "scores": scores,
        "baseline": baseline,
        "robust_scale": robust_scale,
        "is_binary": is_binary,
        "rolling_means": rolling_means
    }
