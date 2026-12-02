from uuid import uuid4

import numpy as np

from app.vision.reid import (
    DetectionEventQueue,
    PassageMatcher,
    TrackEventManager,
    TrackletCandidate,
)


def candidate(
    *,
    camera_id,
    road_end,
    first_seen_at,
    last_seen_at,
    embedding=(1.0, 0.0),
    vehicle_class="4W",
    closed=True,
    event_id=None,
):
    return TrackletCandidate(
        event_id=event_id or uuid4(),
        camera_id=camera_id,
        road_end=road_end,
        first_seen_at=first_seen_at,
        last_seen_at=last_seen_at,
        vehicle_class=vehicle_class,
        embedding=np.asarray(embedding, dtype=np.float32),
        confirmed=True,
        closed=closed,
    )


def test_passage_matcher_links_both_directions_at_the_inclusive_60_second_limit():
    matcher = PassageMatcher()
    north_source = candidate(
        camera_id=1,
        road_end="north",
        first_seen_at=10,
        last_seen_at=20,
    )
    south_destination = candidate(
        camera_id=2,
        road_end="south",
        first_seen_at=80,
        last_seen_at=82,
        closed=False,
    )

    forward = matcher.update(north_source, now=20)
    forward += matcher.update(south_destination, now=82)

    assert len(forward) == 1
    assert forward[0][:2] == (
        north_source.event_id,
        south_destination.event_id,
    )
    assert forward[0][2]

    reverse_matcher = PassageMatcher()
    south_source = candidate(
        camera_id=2,
        road_end="south",
        first_seen_at=100,
        last_seen_at=110,
    )
    north_destination = candidate(
        camera_id=1,
        road_end="north",
        first_seen_at=111,
        last_seen_at=112,
        closed=False,
    )
    reverse = reverse_matcher.update(south_source, now=110)
    reverse += reverse_matcher.update(north_destination, now=112)

    assert len(reverse) == 1
    assert reverse[0][:2] == (
        south_source.event_id,
        north_destination.event_id,
    )


def test_passage_matcher_rejects_late_or_uncertain_pairs():
    matcher = PassageMatcher(min_similarity=0.9)
    source = candidate(
        camera_id=1,
        road_end="north",
        first_seen_at=10,
        last_seen_at=20,
    )
    late = candidate(
        camera_id=2,
        road_end="south",
        first_seen_at=80.001,
        last_seen_at=81,
        embedding=(0.0, 1.0),
    )
    assert matcher.update(source, now=20) == []
    assert matcher.update(late, now=81) == []

    outside_window = candidate(
        camera_id=2,
        road_end="south",
        first_seen_at=80.001,
        last_seen_at=81,
    )
    assert matcher.update(outside_window, now=81) == []


def test_passage_matcher_requires_a_closed_source_and_opposite_road_ends():
    matcher = PassageMatcher()
    open_source = candidate(
        camera_id=1,
        road_end="north",
        first_seen_at=10,
        last_seen_at=20,
        closed=False,
    )
    destination = candidate(
        camera_id=2,
        road_end="south",
        first_seen_at=21,
        last_seen_at=22,
        closed=False,
    )
    assert matcher.update(open_source, now=20) == []
    assert matcher.update(destination, now=22) == []

    same_road_end = candidate(
        camera_id=3,
        road_end="north",
        first_seen_at=21,
        last_seen_at=22,
        closed=False,
    )
    assert matcher.update(same_road_end, now=22) == []


def test_track_event_manager_emits_confirmed_events_and_links_them():
    queue = DetectionEventQueue()
    manager = TrackEventManager(
        event_queue=queue,
        passage_matcher=PassageMatcher(min_similarity=0.9),
    )
    north_detection = {
        "track_id": 1,
        "vehicle_class": "4W",
        "yolo_class_id": 2,
        "yolo_class_name": "car",
        "yolo_class_confidence": 0.93,
        "_reid_embedding": np.asarray([1.0, 0.0]),
    }

    manager.observe(1, "north", north_detection, timestamp=10.0)
    assert queue.pending() == []
    manager.observe(1, "north", north_detection, timestamp=10.1)
    source_event = queue.pending()[0]
    assert source_event["track_id"] == 1
    assert source_event["road_end"] == "north"
    manager.close_camera(1, now=12.0)

    south_detection = {**north_detection, "track_id": 7}
    manager.observe(2, "south", south_detection, timestamp=20.0)
    manager.observe(2, "south", south_detection, timestamp=20.1)

    events = queue.pending()
    assert len(events) == 2
    assert all(event["passage_id"] is not None for event in events)
    assert events[0]["passage_id"] == events[1]["passage_id"]
    assert {event["camera_id"] for event in events} == {1, 2}


def test_event_queue_acknowledges_only_the_revision_that_was_persisted():
    queue = DetectionEventQueue()
    event_id = uuid4()
    event = {"source_event_id": event_id, "confidence": 0.8}
    queue.publish(event)
    original = queue.pending()[0]
    queue.publish({**event, "confidence": 0.9})

    queue.acknowledge(
        [{
            "source_event_id": event_id,
            "revision": original["revision"],
        }]
    )

    pending = queue.pending()
    assert len(pending) == 1
    assert pending[0]["revision"] == original["revision"] + 1
    assert pending[0]["confidence"] == 0.9
