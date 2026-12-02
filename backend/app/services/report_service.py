"""Traffic statistics and report exports built from the persisted detection data.

A "vehicle" is one unique identity: all detections sharing a ``passage_id``
(matched across the North and South cameras) count once, and a detection with
no passage counts by itself.  This is the same identity rule as the recent
detections list.

Timestamps are stored as naive UTC; ranges and hours are reported in PHT
(UTC+8, no daylight saving).
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PHT = timedelta(hours=8)
END_FILTERS = {"both": None, "north": "north", "south": "south"}
MAX_EXPORT_ROWS = 5000

_IDENTITY = (
    "CASE WHEN d.passage_id IS NOT NULL "
    "THEN 'passage:' || d.passage_id::text "
    "ELSE 'event:' || d.source_event_id::text END"
)

_IDENTITIES_CTE = f"""
    WITH events AS (
        SELECT {_IDENTITY} AS identity_id, d.detected_at, d.road_end,
               d.confidence, v.class_code, c.camera_name
        FROM detection_events d
        JOIN vehicle_classes v USING (class_id)
        JOIN cameras c USING (camera_id)
        WHERE d.detected_at >= %(start)s AND d.detected_at < %(end)s
          AND (%(road_end)s::text IS NULL OR d.road_end = %(road_end)s)
    ),
    identities AS (
        SELECT identity_id,
               MIN(detected_at) AS first_seen,
               (ARRAY_AGG(class_code ORDER BY detected_at DESC))[1] AS class_code,
               MAX(confidence) AS confidence,
               ARRAY_AGG(DISTINCT camera_name ORDER BY camera_name) AS cameras
        FROM events
        GROUP BY identity_id
    )
"""


def to_utc(local_pht: datetime) -> datetime:
    """Convert a naive PHT datetime to naive UTC."""
    return local_pht - PHT


def today_range_pht(now_utc: datetime) -> tuple[datetime, datetime]:
    """Return today's [start, end) in naive PHT for the given UTC time."""
    now_pht = now_utc + PHT
    start = now_pht.replace(hour=0, minute=0, second=0, microsecond=0)
    return start, start + timedelta(days=1)


def traffic_summary(
    cursor: Any,
    start_pht: datetime,
    end_pht: datetime,
    road_end: str | None,
) -> dict[str, Any]:
    """Traffic totals, hourly counts and waits, peak, and emergencies."""
    params = {
        "start": to_utc(start_pht),
        "end": to_utc(end_pht),
        "road_end": road_end,
    }
    cursor.execute(
        _IDENTITIES_CTE
        + """
        SELECT
            EXTRACT(HOUR FROM first_seen + interval '8 hours')::int AS hour,
            COUNT(*) FILTER (WHERE class_code = '2W') AS two_w,
            COUNT(*) FILTER (WHERE class_code = '4W') AS four_w,
            COUNT(*) FILTER (WHERE class_code NOT IN ('2W', '4W')) AS other
        FROM identities
        GROUP BY 1
        ORDER BY 1
        """,
        params,
    )
    rows = cursor.fetchall()
    hourly = [
        {
            "hour": f"{row['hour']:02d}:00",
            "two_w": row["two_w"],
            "four_w": row["four_w"],
            "other": row["other"],
        }
        for row in rows
    ]
    two_w = sum(row["two_w"] for row in hourly)
    four_w = sum(row["four_w"] for row in hourly)
    other = sum(row["other"] for row in hourly)

    peak = None
    if hourly:
        top = max(hourly, key=lambda row: row["two_w"] + row["four_w"] + row["other"])
        total = top["two_w"] + top["four_w"] + top["other"]
        peak = {
            "hour": top["hour"],
            "vehicles": total,
            "two_w_share": round(top["two_w"] / total * 100) if total else 0,
        }

    cursor.execute(
        "SELECT COUNT(*) AS count FROM emergency_events e "
        "JOIN signal_logs s ON s.log_id = e.signal_id "
        "WHERE s.started_at >= %(start)s AND s.started_at < %(end)s",
        params,
    )
    emergencies = cursor.fetchone()["count"]

    cursor.execute(
        "SELECT EXTRACT(HOUR FROM arrived_at + interval '8 hours')::int AS hour, "
        "ROUND(AVG(wait_seconds), 1)::float8 AS average_seconds, "
        "COUNT(*) AS vehicles "
        "FROM vehicle_waits "
        "WHERE arrived_at >= %(start)s AND arrived_at < %(end)s "
        "AND (%(road_end)s::text IS NULL OR road_end = %(road_end)s) "
        "GROUP BY 1 ORDER BY 1",
        params,
    )
    hourly_wait = [
        {
            "hour": f"{row['hour']:02d}:00",
            "average_seconds": float(row["average_seconds"]),
            "vehicles": row["vehicles"],
        }
        for row in cursor.fetchall()
    ]

    return {
        "total_vehicles": two_w + four_w + other,
        "two_w": two_w,
        "four_w": four_w,
        "hourly": hourly,
        "hourly_wait": hourly_wait,
        "peak": peak,
        "emergency_activations": emergencies,
    }


def event_history(
    cursor: Any,
    start_pht: datetime,
    end_pht: datetime,
    road_end: str | None,
) -> list[dict[str, Any]]:
    """Unique detections in the range, newest first (capped)."""
    cursor.execute(
        _IDENTITIES_CTE
        + """
        SELECT first_seen + interval '8 hours' AS time_pht, cameras, class_code,
               confidence
        FROM identities
        ORDER BY first_seen DESC
        LIMIT %(limit)s
        """,
        {
            "start": to_utc(start_pht),
            "end": to_utc(end_pht),
            "road_end": road_end,
            "limit": MAX_EXPORT_ROWS,
        },
    )
    return cursor.fetchall()


def emergency_history(
    cursor: Any,
    start_pht: datetime,
    end_pht: datetime,
) -> list[dict[str, Any]]:
    """Emergency activations started in the range, newest first (capped)."""
    cursor.execute(
        "SELECT s.started_at + interval '8 hours' AS started_pht, "
        "s.ended_at + interval '8 hours' AS ended_pht, "
        "e.hold_seconds, s.reason "
        "FROM emergency_events e JOIN signal_logs s ON s.log_id = e.signal_id "
        "WHERE s.started_at >= %(start)s AND s.started_at < %(end)s "
        "ORDER BY s.started_at DESC LIMIT %(limit)s",
        {
            "start": to_utc(start_pht),
            "end": to_utc(end_pht),
            "limit": MAX_EXPORT_ROWS,
        },
    )
    return cursor.fetchall()


def build_table(
    report_type: str,
    cursor: Any,
    start_pht: datetime,
    end_pht: datetime,
    road_end: str | None,
) -> tuple[str, list[str], list[list[Any]]]:
    """Return (title, header, rows) for an exportable report type."""
    if report_type == "Traffic volume":
        summary = traffic_summary(cursor, start_pht, end_pht, road_end)
        rows = [
            [h["hour"], h["two_w"], h["four_w"], h["two_w"] + h["four_w"] + h["other"]]
            for h in summary["hourly"]
        ]
        rows.append(
            ["Total", summary["two_w"], summary["four_w"], summary["total_vehicles"]]
        )
        return "Traffic volume", ["Hour (PHT)", "2W", "4W", "Total"], rows
    if report_type == "Event history":
        rows = [
            [
                row["time_pht"].strftime("%Y-%m-%d %H:%M:%S"),
                " · ".join(row["cameras"]),
                row["class_code"],
                f"{float(row['confidence']) * 100:.1f}%",
            ]
            for row in event_history(cursor, start_pht, end_pht, road_end)
        ]
        return (
            "Event history",
            ["Time (PHT)", "Camera", "Vehicle class", "Confidence"],
            rows,
        )
    if report_type == "Emergency activations":
        rows = [
            [
                row["started_pht"].strftime("%Y-%m-%d %H:%M:%S"),
                row["ended_pht"].strftime("%Y-%m-%d %H:%M:%S")
                if row["ended_pht"]
                else "",
                row["hold_seconds"] if row["hold_seconds"] is not None else "",
                row["reason"] or "",
            ]
            for row in emergency_history(cursor, start_pht, end_pht)
        ]
        return (
            "Emergency activations",
            ["Started (PHT)", "Ended (PHT)", "Hold (s)", "Reason"],
            rows,
        )
    raise ValueError(f"Unsupported report type: {report_type}")


def to_csv(header: list[str], rows: list[list[Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def to_pdf(
    title: str,
    subtitle: str,
    header: list[str],
    rows: list[list[Any]],
) -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, title=title)
    styles = getSampleStyleSheet()
    table = Table([header, *rows] if rows else [header], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    document.build(
        [
            Paragraph(f"SmartLane · {title}", styles["Title"]),
            Paragraph(subtitle, styles["Normal"]),
            Spacer(1, 12),
            table,
        ]
    )
    return buffer.getvalue()
