
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import (
    Column,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    insert,
    select,
)
from sqlalchemy.engine import make_url

from backend.schemas import DetectionReport


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from the project root
load_dotenv(PROJECT_ROOT / ".env")

# Use PostgreSQL when DATABASE_URL is configured.
# Otherwise, use the local SQLite database.
DATABASE_URL = os.getenv("DATABASE_URL")

if DATABASE_URL:
    url = make_url(DATABASE_URL)

    # Use the psycopg 3 driver for PostgreSQL.
    if url.drivername in ("postgres", "postgresql"):
        url = url.set(drivername="postgresql+psycopg")

    engine = create_engine(
        url,
        pool_pre_ping=True,
    )
else:
    DATABASE_PATH = PROJECT_ROOT / "spaceguard.db"

    engine = create_engine(
        f"sqlite:///{DATABASE_PATH.as_posix()}",
        connect_args={"check_same_thread": False},
    )


# Database table
metadata = MetaData()

analysis_reports = Table(
    "analysis_reports",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("channel", String, nullable=False),
    Column("status", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("report_json", Text, nullable=False),
)


def initialize_database():
    metadata.create_all(engine)


def save_report(report: DetectionReport) -> int:
    report_json = report.model_dump_json()

    with engine.begin() as connection:
        result = connection.execute(
            insert(analysis_reports).values(
                channel=report.channel,
                status=report.status,
                created_at=report.created_at.isoformat(),
                report_json=report_json,
            )
        )

        return result.inserted_primary_key[0]


def get_report_by_id(report_id: int):
    statement = (
        select(
            analysis_reports.c.id,
            analysis_reports.c.report_json,
        )
        .where(analysis_reports.c.id == report_id)
    )

    with engine.connect() as connection:
        row = connection.execute(statement).mappings().first()

    if row is None:
        return None

    return {
        "id": row["id"],
        "report": DetectionReport.model_validate_json(
            row["report_json"]
        ),
    }


def get_all_reports():
    statement = (
        select(
            analysis_reports.c.id,
            analysis_reports.c.channel,
            analysis_reports.c.status,
            analysis_reports.c.created_at,
            analysis_reports.c.report_json,
        )
        .order_by(analysis_reports.c.id.desc())
    )

    with engine.connect() as connection:
        rows = connection.execute(statement).mappings().all()

    reports = []

    for row in rows:
        saved_report = json.loads(row["report_json"])
        summary = saved_report["summary"]

        reports.append(
            {
                "id": row["id"],
                "channel": row["channel"],
                "status": row["status"],
                "created_at": row["created_at"],
                "total_points": summary["total_points"],
                "detected_points": summary["detected_points"],
                "event_count": summary["event_count"],
                "threshold": summary["threshold"],
                "percentile": summary["percentile"],
            }
        )

    return reports
