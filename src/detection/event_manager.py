
import numpy as np


def group_anomaly_events(
    anomaly_flags,
    anomaly_scores=None,
    dominant_features=None,
    dominant_signals=None,
    contributing_features=None,
    max_gap=5,
    min_duration=3
):
    """
    Groups nearby anomaly points into events and
    summarizes the detector's information for each event.
    """

    flags = np.asarray(anomaly_flags, dtype=bool)

    if flags.ndim != 1:
        raise ValueError("Anomaly flags must be one-dimensional.")

    if max_gap < 0 or min_duration < 1:
        raise ValueError("Invalid event configuration.")

    total_points = len(flags)

    def prepare_optional_array(values, name):
        if values is None:
            return None

        array = np.asarray(values)

        if array.ndim != 1 or len(array) != total_points:
            raise ValueError(
                f"{name} must be one-dimensional and match "
                "the length of anomaly_flags."
            )

        return array

    scores = prepare_optional_array(
        anomaly_scores, "anomaly_scores"
    )
    features = prepare_optional_array(
        dominant_features, "dominant_features"
    )
    signals = prepare_optional_array(
        dominant_signals, "dominant_signals"
    )
    contributions = prepare_optional_array(
        contributing_features, "contributing_features"
    )

    anomaly_indices = np.flatnonzero(flags)

    if len(anomaly_indices) == 0:
        return []

    # Divide anomaly indices into groups.
    groups = []
    current_group = [anomaly_indices[0]]

    for current_index in anomaly_indices[1:]:

        previous_index = current_group[-1]
        gap = current_index - previous_index - 1

        if gap <= max_gap:
            current_group.append(current_index)
        else:
            groups.append(current_group)
            current_group = [current_index]

    groups.append(current_group)

    events = []

    for group in groups:

        start = int(group[0])
        end = int(group[-1])
        duration = end - start + 1

        if duration < min_duration:
            continue

        event = {
            "start": start,
            "end": end,
            "duration": duration,
            "anomaly_points": len(group)
        }

        # Summarize anomaly scores.
        if scores is not None:
            event_scores = scores[group].astype(np.float64)
            valid_scores = event_scores[np.isfinite(event_scores)]

            if len(valid_scores) > 0:
                event["mean_score"] = float(np.mean(valid_scores))
                event["max_score"] = float(np.max(valid_scores))

        # Find the most frequently dominant feature.
        if features is not None:
            feature_values = features[group].astype(int)
            feature_values = feature_values[feature_values >= 0]

            if len(feature_values) > 0:
                values, counts = np.unique(
                    feature_values,
                    return_counts=True
                )
                event["dominant_feature"] = int(
                    values[np.argmax(counts)]
                )

        # Find the most frequently dominant signal.
        if signals is not None:
            signal_values = signals[group]
            signal_values = signal_values[
                signal_values != "none"
            ]

            if len(signal_values) > 0:
                values, counts = np.unique(
                    signal_values,
                    return_counts=True
                )
                event["dominant_signal"] = str(
                    values[np.argmax(counts)]
                )

        # Summarize contributing feature counts.
        if contributions is not None:
            contribution_values = contributions[group].astype(
                np.float64
            )
            valid_values = contribution_values[
                np.isfinite(contribution_values)
            ]

            if len(valid_values) > 0:
                event["mean_contributing_features"] = float(
                    np.mean(valid_values)
                )
                event["max_contributing_features"] = int(
                    np.max(valid_values)
                )

        events.append(event)

    return events


def check_recovery(
    telemetry,
    event_end,
    baseline_mean,
    tolerance=0.05,
    confirmation_window=30
):
    """
    Checks whether telemetry returns close to its
    previous baseline after an event.
    """

    telemetry = np.asarray(telemetry, dtype=np.float64)

    if telemetry.ndim != 1:
        raise ValueError("Telemetry must be one-dimensional.")

    if not np.isfinite(telemetry).all():
        raise ValueError("Telemetry contains non-finite values.")

    if event_end < -1 or event_end >= len(telemetry):
        raise ValueError("Invalid event end index.")

    if tolerance < 0 or confirmation_window < 1:
        raise ValueError("Invalid recovery configuration.")

    recovery_start = event_end + 1
    recovery_end = recovery_start + confirmation_window

    if recovery_end > len(telemetry):
        return {
            "recovered": False,
            "status": "insufficient_data",
            "recovery_index": None
        }

    recovery_window = telemetry[recovery_start:recovery_end]

    within_baseline = (
        np.abs(recovery_window - baseline_mean) <= tolerance
    )

    if np.all(within_baseline):
        return {
            "recovered": True,
            "status": "recovered",
            "recovery_index": int(recovery_start)
        }

    return {
        "recovered": False,
        "status": "not_recovered",
        "recovery_index": None
    }
