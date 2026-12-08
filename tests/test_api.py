
import io

import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from backend.schemas import (
    AnomalyEvent,
    DetectionReport,
    DetectionSummary,
)


client = TestClient(app)


def create_npy_file(data, filename="telemetry.npy"):
    """Convert a NumPy array into an in-memory .npy upload."""

    buffer = io.BytesIO()
    np.save(buffer, data)
    buffer.seek(0)

    return (
        filename,
        buffer,
        "application/octet-stream",
    )


def create_fake_report(**kwargs):
    """Return a predictable report without running the real detector."""

    return DetectionReport(
        channel=kwargs["channel"],
        status="completed",
        summary=DetectionSummary(
            total_points=len(kwargs["test_telemetry"]),
            detected_points=10,
            event_count=1,
            threshold=1.5,
            percentile=99,
        ),
        events=[
            AnomalyEvent(
                start=100,
                end=109,
                duration=10,
                anomaly_points=10,
                dominant_feature=0,
                dominant_signal="std_change",
            )
        ],
    )


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_detect_accepts_valid_numpy_files(monkeypatch):
    monkeypatch.setattr(
        "backend.main.create_detection_report",
        create_fake_report,
    )

    train_data = np.random.rand(600, 25)
    test_data = np.random.rand(200, 25)

    response = client.post(
        "/detect?channel=P-1",
        files={
            "train_file": create_npy_file(
                train_data,
                "train.npy",
            ),
            "test_file": create_npy_file(
                test_data,
                "test.npy",
            ),
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["channel"] == "P-1"
    assert result["status"] == "completed"
    assert result["summary"]["total_points"] == 200
    assert result["summary"]["detected_points"] == 10
    assert len(result["events"]) == 1


def test_detect_rejects_invalid_file_extension():
    train_data = np.random.rand(600, 25)
    test_data = np.random.rand(200, 25)

    response = client.post(
        "/detect?channel=P-1",
        files={
            "train_file": create_npy_file(
                train_data,
                "train.txt",
            ),
            "test_file": create_npy_file(
                test_data,
                "test.npy",
            ),
        },
    )

    assert response.status_code == 400
    assert "Only .npy" in response.json()["detail"]


def test_detect_rejects_mismatched_features(monkeypatch):
    monkeypatch.setattr(
        "backend.main.create_detection_report",
        create_fake_report,
    )

    train_data = np.random.rand(600, 25)
    test_data = np.random.rand(200, 55)

    response = client.post(
        "/detect?channel=P-1",
        files={
            "train_file": create_npy_file(
                train_data,
                "train.npy",
            ),
            "test_file": create_npy_file(
                test_data,
                "test.npy",
            ),
        },
    )

    assert response.status_code == 400
    assert "feature counts must match" in response.json()["detail"]


def test_detect_rejects_non_finite_values():
    train_data = np.random.rand(600, 25)
    test_data = np.random.rand(200, 25)

    test_data[10, 0] = np.nan

    response = client.post(
        "/detect?channel=P-1",
        files={
            "train_file": create_npy_file(
                train_data,
                "train.npy",
            ),
            "test_file": create_npy_file(
                test_data,
                "test.npy",
            ),
        },
    )

    assert response.status_code == 400
    assert "non-finite" in response.json()["detail"]
