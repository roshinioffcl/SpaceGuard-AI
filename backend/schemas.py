
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class AnomalyEvent(BaseModel):
    """Represents one detected anomaly event."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    duration: int = Field(gt=0)
    anomaly_points: int = Field(ge=0)

    mean_score: float | None = None
    max_score: float | None = None

    dominant_feature: int | None = None
    dominant_signal: Literal[
        "mean_change",
        "std_change",
        "none",
    ] | None = None

    mean_contributing_features: float | None = None
    max_contributing_features: int | None = None


class DetectionSummary(BaseModel):
    """Summary of the anomaly detection run."""

    total_points: int = Field(ge=0)
    detected_points: int = Field(ge=0)
    event_count: int = Field(ge=0)

    threshold: float
    percentile: float = Field(gt=0, lt=100)


class TelemetryChartData(BaseModel):
    """Point-by-point telemetry and detection results for charts."""

    sample_indices: list[int]
    telemetry: list[list[float]]
    anomaly_scores: list[float | None]
    anomaly_flags: list[bool]
    feature_count: int


class DetectionReport(BaseModel):
    """Complete response returned by SpaceGuard AI."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "channel": "P-1",
                    "status": "completed",
                    "summary": {
                        "total_points": 8505,
                        "detected_points": 795,
                        "event_count": 56,
                        "threshold": 1.093,
                        "percentile": 99.0,
                    },
                    "events": [],
                }
            ]
        }
    )

    channel: str
    status: Literal["completed", "failed"]

    summary: DetectionSummary
    events: list[AnomalyEvent]
    chart_data: TelemetryChartData

    created_at: datetime = Field(
        default_factory=datetime.now
    )
