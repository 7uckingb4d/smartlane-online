from datetime import datetime, timezone
from threading import RLock
from uuid import uuid4

from app.services.vehicle_wait_service import (
    VehicleWaitRepository,
    VehicleWaitTracker,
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
    def __init__(self):
        self.query = None
        self.parameters = None

    def execute(self, query, parameters):
        self.query = query
        self.parameters = parameters


def inference_status(timestamp, track_ids):
    return {
        "camera_results": {
            "7": {
                "camera_id": 7,
                "timestamp": timestamp,
                "status": "ok",
                "detections": [{"track_id": track_id} for track_id in track_ids],
            }
        }
    }


def traffic_control(north_light):
    return {
        "automatic_available": True,
        "signals": [
            {"end": "north", "light": north_light},
            {"end": "south", "light": "red"},
        ],
    }


def test_tracker_records_wait_until_the_end_receives_green():
    tracker = VehicleWaitTracker()
    road_ends = {7: "north"}
    tracker.observe(
        inference_status(99, []),
        traffic_control("red"),
        road_ends,
        observed_at=datetime.fromtimestamp(99, timezone.utc),
    )

    assert tracker.observe(
        inference_status(100, [12]),
        traffic_control("red"),
        road_ends,
        observed_at=datetime.fromtimestamp(100, timezone.utc),
    ) == []

    completed = tracker.observe(
        inference_status(109, [12]),
        traffic_control("green"),
        road_ends,
        observed_at=datetime.fromtimestamp(109, timezone.utc),
    )

    assert len(completed) == 1
    assert completed[0]["arrived_at"] == datetime.fromtimestamp(
        100,
        timezone.utc,
    ).replace(tzinfo=None)
    assert completed[0]["granted_at"] == datetime.fromtimestamp(
        109,
        timezone.utc,
    ).replace(tzinfo=None)
    tracker.acknowledge(completed)
    assert tracker.observe(
        inference_status(110, [12]),
        traffic_control("green"),
        road_ends,
        observed_at=datetime.fromtimestamp(110, timezone.utc),
    ) == []


def test_tracker_records_zero_wait_for_an_immediately_green_end():
    tracker = VehicleWaitTracker()
    tracker.observe(
        inference_status(99, []),
        traffic_control("red"),
        {7: "north"},
        observed_at=datetime.fromtimestamp(99, timezone.utc),
    )

    completed = tracker.observe(
        inference_status(100, [12]),
        traffic_control("green"),
        {7: "north"},
        observed_at=datetime.fromtimestamp(104, timezone.utc),
    )

    assert len(completed) == 1
    assert completed[0]["granted_at"] == completed[0]["arrived_at"]


def test_tracker_excludes_tracks_already_active_when_collection_starts():
    tracker = VehicleWaitTracker()

    completed = tracker.observe(
        inference_status(100, [12]),
        traffic_control("green"),
        {7: "north"},
        observed_at=datetime.fromtimestamp(100, timezone.utc),
    )

    assert completed == []


def test_tracker_retries_completed_wait_if_track_disappears_before_ack():
    tracker = VehicleWaitTracker()
    road_ends = {7: "north"}
    tracker.observe(
        inference_status(99, []),
        traffic_control("red"),
        road_ends,
        observed_at=datetime.fromtimestamp(99, timezone.utc),
    )
    tracker.observe(
        inference_status(100, [12]),
        traffic_control("red"),
        road_ends,
        observed_at=datetime.fromtimestamp(100, timezone.utc),
    )
    completed = tracker.observe(
        inference_status(109, [12]),
        traffic_control("green"),
        road_ends,
        observed_at=datetime.fromtimestamp(109, timezone.utc),
    )

    retry = tracker.observe(
        inference_status(110, []),
        traffic_control("green"),
        road_ends,
        observed_at=datetime.fromtimestamp(110, timezone.utc),
    )

    assert retry[0]["wait_id"] == completed[0]["wait_id"]
    tracker.acknowledge(retry)
    assert tracker.observe(
        inference_status(111, []),
        traffic_control("green"),
        road_ends,
        observed_at=datetime.fromtimestamp(111, timezone.utc),
    ) == []


def test_repository_persists_wait_duration_idempotently():
    connection = FakeConnection()
    cursor = FakeCursor()
    repository = VehicleWaitRepository(connection, cursor, RLock())
    arrived_at = datetime.fromtimestamp(100, timezone.utc).replace(tzinfo=None)
    wait_id = uuid4()

    repository.persist([{
        "wait_id": wait_id,
        "camera_id": 7,
        "track_id": 12,
        "road_end": "north",
        "arrived_at": arrived_at,
        "granted_at": datetime.fromtimestamp(109, timezone.utc).replace(
            tzinfo=None,
        ),
    }])

    assert "ON CONFLICT (wait_id) DO NOTHING" in cursor.query
    assert cursor.parameters[0] == str(wait_id)
    assert cursor.parameters[-1] == 9
    assert connection.commits == 1
    assert connection.rollbacks == 0
