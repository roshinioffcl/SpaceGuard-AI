import os
import io
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.service import create_detection_report
from backend.database import (
    initialize_database,
    save_report,
    get_all_reports,
    get_report_by_id,
)


app = FastAPI(
    title="SpaceGuard AI",
    description="Spacecraft telemetry anomaly detection API",
    version="1.0.0",
)

# Initialize persistent storage.
initialize_database()


# Allow the React frontend to communicate with this API.
allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



async def load_npy_upload(file: UploadFile) -> np.ndarray:
    """Load and validate an uploaded NumPy telemetry file."""

    if not file.filename or Path(file.filename).suffix.lower() != ".npy":
        raise HTTPException(
            status_code=400,
            detail="Only .npy telemetry files are accepted.",
        )

    try:
        content = await file.read()

        if not content:
            raise ValueError("Uploaded file is empty.")

        telemetry = np.load(
            io.BytesIO(content),
            allow_pickle=False,
        )

        if telemetry.ndim != 2:
            raise ValueError("Telemetry must be a 2D array.")

        if telemetry.shape[0] == 0 or telemetry.shape[1] == 0:
            raise ValueError("Telemetry array cannot be empty.")

        if not np.issubdtype(telemetry.dtype, np.number):
            raise ValueError("Telemetry must contain numeric values.")

        if not np.isfinite(telemetry).all():
            raise ValueError("Telemetry contains non-finite values.")

        return telemetry.astype(np.float64, copy=False)

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid telemetry file: {exc}",
        ) from exc
    finally:
        await file.close()


@app.get("/")
def root():
    return {
        "message": "Welcome to SpaceGuard AI",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "SpaceGuard AI",
    }


@app.post("/detect")
async def detect(
    channel: str,
    train_file: UploadFile = File(...),
    test_file: UploadFile = File(...),
):
    """Upload telemetry, detect anomalies and save the report."""

    train_data = await load_npy_upload(train_file)
    test_data = await load_npy_upload(test_file)

    if train_data.shape[1] != test_data.shape[1]:
        raise HTTPException(
            status_code=400,
            detail="Training and test feature counts must match.",
        )

    # Use the last 20% of training telemetry as validation data.
    split_index = int(len(train_data) * 0.8)

    training_data = train_data[:split_index]
    validation_data = train_data[split_index:]

    if len(validation_data) < 120:
        raise HTTPException(
            status_code=400,
            detail="Insufficient validation telemetry. At least 120 points are required.",
        )

    if len(training_data) < 30:
        raise HTTPException(
            status_code=400,
            detail="Insufficient training telemetry.",
        )

    try:
        report = create_detection_report(
            channel=channel,
            validation_telemetry=validation_data,
            test_telemetry=test_data,
            window_size=30,
            percentile=99,
            max_gap=0,
            min_duration=3,
        )

        # Save the complete report to SQLite.
        save_report(report)

        # Keep the existing response format unchanged.
        return report

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during anomaly detection.",
        ) from exc


@app.get("/reports")
def list_reports():
    """Return a list of all saved analysis reports."""

    reports = get_all_reports()

    return {
        "total": len(reports),
        "reports": reports,
    }


@app.get("/reports/{report_id}")
def retrieve_report(report_id: int):
    """Return a complete saved analysis report."""

    result = get_report_by_id(report_id)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Analysis report not found.",
        )

    return result
