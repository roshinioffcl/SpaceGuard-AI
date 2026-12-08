
import numpy as np

from src.detection.detection_pipeline import run_detection_pipeline

from backend.schemas import (
    AnomalyEvent,
    DetectionSummary,
    DetectionReport,
    TelemetryChartData,
)


def select_chart_indices(
    total_points,
    anomaly_flags,
    events,
    max_points=2000,
):
    """Select a compact set of chart points while prioritizing anomalies."""

    if total_points <= max_points:
        return np.arange(total_points)

    flagged_indices = np.flatnonzero(anomaly_flags)

    # Preserve detected event boundaries as well.
    event_boundaries = []

    for event in events:
        event_boundaries.extend([
            event["start"],
            event["end"],
        ])

    event_boundaries = np.asarray(
        event_boundaries, dtype=int
    )

    event_boundaries = event_boundaries[
        (event_boundaries >= 0) &
        (event_boundaries < total_points)
    ]

    important_indices = np.unique(
        np.concatenate([flagged_indices, event_boundaries])
    )

    # If important points exceed the limit, sample them evenly.
    if len(important_indices) >= max_points:
        positions = np.linspace(
            0,
            len(important_indices) - 1,
            max_points,
            dtype=int,
        )
        return important_indices[positions]

    # Fill the remaining chart capacity with normal telemetry points.
    normal_indices = np.setdiff1d(
        np.arange(total_points),
        important_indices,
        assume_unique=True,
    )

    remaining = max_points - len(important_indices)

    if len(normal_indices) > remaining and remaining > 0:
        positions = np.linspace(
            0,
            len(normal_indices) - 1,
            remaining,
            dtype=int,
        )
        normal_indices = normal_indices[positions]

    return np.sort(
        np.concatenate([important_indices, normal_indices])
    )


def create_detection_report(
    channel,
    validation_telemetry,
    test_telemetry,
    window_size=30,
    percentile=99,
    max_gap=0,
    min_duration=3,
) -> DetectionReport:

    pipeline_output = run_detection_pipeline(
        validation_telemetry=validation_telemetry,
        test_telemetry=test_telemetry,
        window_size=window_size,
        percentile=percentile,
        max_gap=max_gap,
        min_duration=min_duration,
    )

    results = pipeline_output["detection_results"]

    events = [
        AnomalyEvent(**event)
        for event in pipeline_output["events"]
    ]

    anomaly_flags = results["anomaly_flags"]
    anomaly_scores = results["anomaly_scores"]

    summary = DetectionSummary(
        total_points=len(anomaly_flags),
        detected_points=int(anomaly_flags.sum()),
        event_count=len(events),
        threshold=float(results["final_threshold"]),
        percentile=percentile,
    )

    # Prepare a smaller dataset for frontend charts.
    telemetry = np.asarray(test_telemetry, dtype=np.float64)

    chart_indices = select_chart_indices(
        total_points=len(telemetry),
        anomaly_flags=anomaly_flags,
        events=pipeline_output["events"],
    )

    selected_scores = anomaly_scores[chart_indices]

    chart_data = TelemetryChartData(
        sample_indices=chart_indices.tolist(),
        telemetry=telemetry[chart_indices].tolist(),
        anomaly_scores=[
            float(score) if np.isfinite(score) else None
            for score in selected_scores
        ],
        anomaly_flags=anomaly_flags[chart_indices].tolist(),
        feature_count=int(telemetry.shape[1]),
    )

    return DetectionReport(
        channel=channel,
        status="completed",
        summary=summary,
        events=events,
        chart_data=chart_data,
    )
