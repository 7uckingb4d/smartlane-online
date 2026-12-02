from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, ContextManager


class UnknownDetectionVehicleClass(RuntimeError):
    """Raised when an event class has no normalized vehicle_classes row."""


class DetectionEventRepository:
    """Idempotently persist worker track events in the shared PostgreSQL database."""

    RECENT_UNIQUE_EVENTS_QUERY = """
        WITH event_rows AS (
            SELECT
                CASE
                    WHEN observed.passage_id IS NOT NULL
                    THEN 'passage:' || observed.passage_id::text
                    ELSE 'event:' || observed.source_event_id::text
                END AS identity_id,
                observed.event_id,
                observed.detected_at,
                observed.camera_name,
                observed.road_end_label,
                observed.confidence,
                observed.class_code,
                observed.class_label,
                observed.yolo_class_id,
                observed.yolo_class_name,
                observed.passage_id IS NOT NULL AS reid_matched,
                ROW_NUMBER() OVER (
                    PARTITION BY CASE
                        WHEN observed.passage_id IS NOT NULL
                        THEN 'passage:' || observed.passage_id::text
                        ELSE 'event:' || observed.source_event_id::text
                    END
                    ORDER BY observed.detected_at DESC, observed.event_id DESC
                ) AS latest_rank
            FROM (
                SELECT
                    detections.*,
                    cameras.camera_name,
                    vehicle_classes.class_code,
                    vehicle_classes.class_label,
                    CASE detections.road_end
                        WHEN 'north' THEN 'North End'
                        WHEN 'south' THEN 'South End'
                        ELSE 'Unknown End'
                    END AS road_end_label
                FROM detection_events AS detections
                JOIN cameras USING (camera_id)
                JOIN vehicle_classes USING (class_id)
            ) AS observed
        ),
        identity_locations AS (
            SELECT
                identity_id,
                BOOL_OR(reid_matched) AS reid_matched,
                ARRAY_AGG(
                    DISTINCT camera_name || ' / ' || road_end_label
                    ORDER BY camera_name || ' / ' || road_end_label
                ) AS locations
            FROM event_rows
            GROUP BY identity_id
        )
        SELECT
            latest.identity_id,
            latest.detected_at AT TIME ZONE 'UTC' AS detected_at,
            identity_summary.locations,
            latest.class_code,
            latest.class_label,
            latest.yolo_class_id,
            latest.yolo_class_name,
            latest.confidence,
            identity_summary.reid_matched
        FROM event_rows AS latest
        JOIN identity_locations AS identity_summary USING (identity_id)
        WHERE latest.latest_rank = 1
        ORDER BY latest.detected_at DESC, latest.event_id DESC
        LIMIT %s
    """

    def __init__(
        self,
        connection: Any,
        cursor: Any,
        database_lock: ContextManager[Any],
    ) -> None:
        self._connection = connection
        self._cursor = cursor
        self._database_lock = database_lock

    def list_recent_unique_events(self, limit: int = 10) -> list[dict[str, Any]]:
        if self._connection is None or self._cursor is None:
            raise RuntimeError("The detection-event database is unavailable.")
        if not 1 <= limit <= 10:
            raise ValueError("Recent unique detection limit must be from 1 to 10.")

        with self._database_lock:
            try:
                self._cursor.execute(self.RECENT_UNIQUE_EVENTS_QUERY, (limit,))
                return [dict(row) for row in self._cursor.fetchall()]
            except Exception:
                self._connection.rollback()
                raise

    def persist_events(self, events: list[dict[str, Any]]) -> None:
        if self._connection is None or self._cursor is None:
            raise RuntimeError("The detection-event database is unavailable.")
        if not events:
            return

        with self._database_lock:
            try:
                for event in events:
                    self._persist_event(event)
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def _persist_event(self, event: dict[str, Any]) -> None:
        self._cursor.execute(
            "SELECT class_id FROM vehicle_classes WHERE class_code = %s",
            (event["class_code"],),
        )
        vehicle_class = self._cursor.fetchone()
        if vehicle_class is None:
            raise UnknownDetectionVehicleClass(
                "No vehicle_classes row exists for event class "
                f"{event['class_code']!r}."
            )

        self._cursor.execute(
            "INSERT INTO detection_events ("
            "camera_id, class_id, track_id, road_end, confidence, detected_at, "
            "source_event_id, source_revision, passage_id, "
            "yolo_class_id, yolo_class_name"
            ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (source_event_id) DO UPDATE SET "
            "camera_id = EXCLUDED.camera_id, "
            "class_id = EXCLUDED.class_id, "
            "track_id = EXCLUDED.track_id, "
            "road_end = EXCLUDED.road_end, "
            "confidence = EXCLUDED.confidence, "
            "detected_at = EXCLUDED.detected_at, "
            "passage_id = EXCLUDED.passage_id, "
            "yolo_class_id = EXCLUDED.yolo_class_id, "
            "yolo_class_name = EXCLUDED.yolo_class_name, "
            "source_revision = EXCLUDED.source_revision "
            "WHERE EXCLUDED.source_revision > detection_events.source_revision",
            (
                event["camera_id"],
                vehicle_class["class_id"],
                event["track_id"],
                event.get("road_end"),
                event["confidence"],
                self._utc_naive(event["detected_at"]),
                event["source_event_id"],
                event["revision"],
                event["passage_id"],
                event["yolo_class_id"],
                event["yolo_class_name"],
            ),
        )

    @staticmethod
    def _utc_naive(value: datetime | str) -> datetime:
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).replace(tzinfo=None)
