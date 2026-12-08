
from datetime import datetime

import pytest
from pydantic import ValidationError

from backend.schemas import (
    AnomalyEvent,
    DetectionSummary,
    DetectionReport,
)


def test_create_anomaly_event():
    event = AnomalyEvent(
        start=100,
        end=120,
        duration=21,
        anomaly_points=18,
        mean_score=1.25,
        max_score=2.4,
        dominant_feature=0,
        dominant_signal="std_change",
    )

    assert event.start == 100
    assert event.end == 120
    assert event.duration == 21


def test_reject_negative_start():
    with pytest.raises(ValidationError):
        AnomalyEvent(
            start=-1,
            end=10,
            duration=12,
            anomaly_points=10,
        )


def test_create_detection_summary():
    summary = DetectionSummary(
        total_points=8505,
        detected_points=795,
        event_count=56,
        threshold=1.093,
        percentile=99,
    )

    assert summary.total_points == 8505
    assert summary.event_count == 56


def test_reject_invalid_percentile():
    with pytest.raises(ValidationError):
        DetectionSummary(
            total_points=100,
            detected_points=10,
            event_count=2,
            threshold=1.0,
            percentile=100,
        )


def test_create_complete_detection_report():
    report = DetectionReport(
        channel="P-1",
        status="completed",
        summary=DetectionSummary(
            total_points=100,
            detected_points=10,
            event_count=1,
            threshold=1.5,
            percentile=99,
        ),
        events=[
            AnomalyEvent(
                start=20,
                end=29,
                duration=10,
                anomaly_points=10,
                dominant_feature=0,
            )
        ],
    )

    assert report.channel == "P-1"
    assert len(report.events) == 1
    assert isinstance(report.created_at, datetime)


def test_report_serializes_to_json():
    report = DetectionReport(
        channel="P-1",
        status="completed",
        summary=DetectionSummary(
            total_points=100,
            detected_points=10,
            event_count=1,
            threshold=1.5,
            percentile=99,
        ),
        events=[],
    )

    data = report.model_dump(mode="json")

    assert data["channel"] == "P-1"
    assert data["status"] == "completed"
    assert isinstance(data["created_at"], str)
