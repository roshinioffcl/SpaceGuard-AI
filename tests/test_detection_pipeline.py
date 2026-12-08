
import numpy as np

from src.detection.detection_pipeline import (
    run_detection_pipeline,
)


def test_pipeline_returns_expected_structure():
    rng = np.random.default_rng(42)

    validation = rng.normal(
        0, 1, size=(300, 3)
    )

    test = rng.normal(
        0, 1, size=(150, 3)
    )

    result = run_detection_pipeline(
        validation_telemetry=validation,
        test_telemetry=test,
        window_size=10,
        percentile=95,
        max_gap=0,
        min_duration=1,
    )

    assert "detection_results" in result
    assert "events" in result
    assert "event_count" in result

    assert isinstance(result["events"], list)
    assert result["event_count"] == len(result["events"])


def test_pipeline_returns_correct_score_length():
    rng = np.random.default_rng(42)

    validation = rng.normal(
        0, 1, size=(300, 3)
    )

    test = rng.normal(
        0, 1, size=(150, 3)
    )

    result = run_detection_pipeline(
        validation_telemetry=validation,
        test_telemetry=test,
        window_size=10,
        percentile=95,
        max_gap=0,
        min_duration=1,
    )

    detection = result["detection_results"]

    assert len(detection["anomaly_scores"]) == len(test)
    assert len(detection["anomaly_flags"]) == len(test)


def test_pipeline_uses_boolean_anomaly_flags():
    rng = np.random.default_rng(42)

    validation = rng.normal(
        0, 1, size=(300, 3)
    )

    test = rng.normal(
        0, 1, size=(150, 3)
    )

    result = run_detection_pipeline(
        validation_telemetry=validation,
        test_telemetry=test,
        window_size=10,
        percentile=95,
        max_gap=0,
        min_duration=1,
    )

    flags = result["detection_results"]["anomaly_flags"]

    assert flags.dtype == bool
