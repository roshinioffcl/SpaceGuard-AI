
import numpy as np
import pytest

from src.detection.event_manager import (
    group_anomaly_events,
)


def test_groups_consecutive_anomalies():
    flags = np.array([
        False, True, True, True, False,
        False, True, True, False
    ])

    events = group_anomaly_events(
        flags,
        max_gap=0,
        min_duration=1,
    )

    assert len(events) == 2

    assert events[0]["start"] == 1
    assert events[0]["end"] == 3

    assert events[1]["start"] == 6
    assert events[1]["end"] == 7


def test_merges_events_within_max_gap():
    flags = np.array([
        False, True, True, False,
        True, True, False
    ])

    events = group_anomaly_events(
        flags,
        max_gap=1,
        min_duration=1,
    )

    assert len(events) == 1
    assert events[0]["start"] == 1
    assert events[0]["end"] == 5


def test_filters_short_events():
    flags = np.array([
        False, True, False,
        True, True, True, False
    ])

    events = group_anomaly_events(
        flags,
        max_gap=0,
        min_duration=2,
    )

    assert len(events) == 1
    assert events[0]["start"] == 3
    assert events[0]["end"] == 5


def test_no_anomalies_returns_empty_list():
    flags = np.zeros(10, dtype=bool)

    events = group_anomaly_events(flags)

    assert events == []


def test_event_contains_duration_and_point_count():
    flags = np.array([
        True, True, True, False
    ])

    events = group_anomaly_events(
        flags,
        max_gap=0,
        min_duration=1,
    )

    assert events[0]["duration"] == 3
    assert events[0]["anomaly_points"] == 3


def test_rejects_mismatched_metadata_lengths():
    flags = np.array([True, False, True])
    scores = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        group_anomaly_events(
            flags,
            anomaly_scores=scores,
        )
