from datetime import datetime, timezone

from fastapi.testclient import TestClient

import app.main as backend_main
from app.routers.auth import get_current_user


class RecentEventsCursor:
    def __init__(self, rows):
        self.rows = rows
        self.query = None
        self.parameters = None

    def execute(self, query, parameters):
        self.query = query
        self.parameters = parameters

    def fetchall(self):
        return self.rows


def test_recent_detection_endpoint_returns_unique_event_rows(monkeypatch):
    row = {
        "identity_id": "passage:7f0d95e3-7d5f-45dc-8fa4-b467897ea1e2",
        "detected_at": datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc),
        "locations": ["North camera / North End", "South camera / South End"],
        "class_code": "4W",
        "class_label": "Four-wheeler (car, van)",
        "yolo_class_id": 2,
        "yolo_class_name": "car",
        "confidence": 0.94,
        "reid_matched": True,
    }
    cursor = RecentEventsCursor([row])
    monkeypatch.setattr(backend_main, "connection", object())
    monkeypatch.setattr(backend_main, "cursor", cursor)
    monkeypatch.setitem(
        backend_main.app.dependency_overrides,
        get_current_user,
        lambda: {"user_id": "test-user"},
    )
    monkeypatch.delenv("VISION_WORKER_TOKEN", raising=False)

    response = TestClient(backend_main.app).get(
        "/api/v1/detection-events/recent",
    )

    assert response.status_code == 200
    assert response.json() == [{
        **row,
        "detected_at": "2026-12-01T08:30:00Z",
    }]
    assert cursor.parameters == (10,)
    assert "ROW_NUMBER() OVER" in cursor.query
    assert "ARRAY_AGG(" in cursor.query
    assert "'passage:'" in cursor.query
    assert "'event:'" in cursor.query
    assert "camera_name || ' / ' || road_end_label" in cursor.query
    assert "latest.latest_rank = 1" in cursor.query
    assert "ORDER BY latest.detected_at DESC" in cursor.query


def test_recent_detection_endpoint_caps_the_requested_limit(monkeypatch):
    monkeypatch.setitem(
        backend_main.app.dependency_overrides,
        get_current_user,
        lambda: {"user_id": "test-user"},
    )
    monkeypatch.delenv("VISION_WORKER_TOKEN", raising=False)

    response = TestClient(backend_main.app).get(
        "/api/v1/detection-events/recent?limit=11",
    )

    assert response.status_code == 422


def test_recent_detection_endpoint_requires_authentication(monkeypatch):
    monkeypatch.delenv("VISION_WORKER_TOKEN", raising=False)

    response = TestClient(backend_main.app).get(
        "/api/v1/detection-events/recent",
    )

    assert response.status_code == 401
