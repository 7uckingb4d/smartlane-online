import asyncio
from datetime import datetime
from threading import RLock
from uuid import uuid4

import pytest

from app.services.detection_event_consumer import DetectionEventConsumer
from app.services.detection_event_repository import (
    DetectionEventRepository,
    UnknownDetectionVehicleClass,
)


class FakeConnection:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class FakeCursor:
    def __init__(self, class_id=4, execute_error=None):
        self.class_id = class_id
        self.execute_error = execute_error
        self.calls = []

    def execute(self, query, parameters):
        self.calls.append((query, parameters))
        if self.execute_error is not None:
            raise self.execute_error

    def fetchone(self):
        return {"class_id": self.class_id} if self.class_id is not None else None


def event_payload():
    return {
        "source_event_id": str(uuid4()),
        "revision": 2,
        "camera_id": 7,
        "track_id": 3,
        "road_end": "north",
        "passage_id": str(uuid4()),
        "class_code": "4W",
        "yolo_class_id": 2,
        "yolo_class_name": "car",
        "confidence": 0.94,
        "detected_at": "2025-01-02T03:04:05+02:00",
    }


def test_detection_event_repository_maps_database_class_and_uses_revisioned_upsert():
    connection = FakeConnection()
    cursor = FakeCursor(class_id=12)
    repository = DetectionEventRepository(connection, cursor, RLock())

    repository.persist_events([event_payload()])

    assert connection.commits == 1
    assert connection.rollbacks == 0
    assert len(cursor.calls) == 2
    insert_query, values = cursor.calls[1]
    assert "ON CONFLICT (source_event_id) DO UPDATE" in insert_query
    assert "EXCLUDED.source_revision > detection_events.source_revision" in insert_query
    assert values[1] == 12
    assert values[3] == "north"
    assert values[5] == datetime(2025, 1, 2, 1, 4, 5)


def test_detection_event_repository_rolls_back_unknown_database_class():
    connection = FakeConnection()
    cursor = FakeCursor(class_id=None)
    repository = DetectionEventRepository(connection, cursor, RLock())

    with pytest.raises(UnknownDetectionVehicleClass, match="4W"):
        repository.persist_events([event_payload()])

    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert len(cursor.calls) == 1


def test_detection_event_repository_rolls_back_failed_recent_event_query():
    connection = FakeConnection()
    cursor = FakeCursor(execute_error=RuntimeError("query failed"))
    repository = DetectionEventRepository(connection, cursor, RLock())

    with pytest.raises(RuntimeError, match="query failed"):
        repository.list_recent_unique_events()

    assert connection.rollbacks == 1
    assert len(cursor.calls) == 1


def test_consumer_persists_before_acknowledging_worker_events():
    event = event_payload()
    operations = []

    class Client:
        async def get_pending_detection_events(self, limit=100):
            assert limit == 50
            return {"events": [event]}

        async def acknowledge_detection_events(self, events):
            operations.append(("ack", events))
            return {"acknowledged": len(events)}

    class Repository:
        def persist_events(self, events):
            operations.append(("persist", events))

    consumer = DetectionEventConsumer(
        Client(),
        Repository(),
        batch_size=50,
    )

    count = asyncio.run(consumer.consume_once())

    assert count == 1
    assert [operation[0] for operation in operations] == ["persist", "ack"]
    assert operations[1][1] == [{
        "source_event_id": event["source_event_id"],
        "revision": event["revision"],
    }]


def test_consumer_does_not_acknowledge_when_database_commit_fails():
    operations = []

    class Client:
        async def get_pending_detection_events(self, limit=100):
            return {"events": [event_payload()]}

        async def acknowledge_detection_events(self, events):
            operations.append("ack")
            return {"acknowledged": len(events)}

    class Repository:
        def persist_events(self, events):
            raise RuntimeError("database unavailable")

    consumer = DetectionEventConsumer(Client(), Repository())

    with pytest.raises(RuntimeError, match="database unavailable"):
        asyncio.run(consumer.consume_once())

    assert operations == []
