
from .statistical_detector import detect_anomalies
from .event_manager import group_anomaly_events


def run_detection_pipeline(
    validation_telemetry,
    test_telemetry,
    window_size=30,
    percentile=99,
    max_gap=0,
    min_duration=3
):
    """
    Run the complete statistical anomaly detection pipeline.
    """

    # Step 1: Detect anomalous telemetry points.
    results = detect_anomalies(
        validation_telemetry=validation_telemetry,
        test_telemetry=test_telemetry,
        window_size=window_size,
        percentile=percentile
    )

    # Step 2: Group consecutive detections into events.
    events = group_anomaly_events(
        anomaly_flags=results["anomaly_flags"],
        anomaly_scores=results["anomaly_scores"],
        dominant_features=results["dominant_features"],
        dominant_signals=results["dominant_signals"],
        contributing_features=results["contributing_features"],
        max_gap=max_gap,
        min_duration=min_duration
    )

    return {
        "detection_results": results,
        "events": events,
        "event_count": len(events)
    }
