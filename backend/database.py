
import json
import sqlite3
from pathlib import Path

from backend.schemas import DetectionReport

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "spaceguard.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                report_json TEXT NOT NULL
            )
            """
        )
        connection.commit()


def save_report(report: DetectionReport) -> int:
    report_json = report.model_dump_json()

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO analysis_reports (
                channel, status, created_at, report_json
            ) VALUES (?, ?, ?, ?)
            """,
            (
                report.channel,
                report.status,
                report.created_at.isoformat(),
                report_json,
            ),
        )
        connection.commit()
        return cursor.lastrowid


def get_report_by_id(report_id: int):
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, report_json
            FROM analysis_reports
            WHERE id = ?
            """,
            (report_id,),
        ).fetchone()

    if row is None:
        return None

    return {
        "id": row["id"],
        "report": DetectionReport.model_validate_json(row["report_json"]),
    }


def get_all_reports():
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, channel, status, created_at, report_json
            FROM analysis_reports
            ORDER BY id DESC
            """
        ).fetchall()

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
