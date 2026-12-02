from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from typing import Any

import numpy as np


PASSAGE_MATCH_WINDOW_SECONDS = 60.0
PASSAGE_MATCH_MIN_SIMILARITY = 0.82


@dataclass(frozen=True)
class TrackletCandidate:
    event_id: uuid.UUID
    camera_id: int
    road_end: str | None
    first_seen_at: float
    last_seen_at: float
    vehicle_class: str
    embedding: np.ndarray | None
    confirmed: bool
    closed: bool
    passage_id: uuid.UUID | None = None


class PassageMatcher:
    """Link one confirmed tracklet per road end for a single vehicle passage."""

    def __init__(
        self,
        *,
        max_gap_seconds: float = PASSAGE_MATCH_WINDOW_SECONDS,
        min_similarity: float = PASSAGE_MATCH_MIN_SIMILARITY,
    ) -> None:
        if not isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("Passage match window must be positive and finite.")
        if not isfinite(min_similarity) or not -1 <= min_similarity <= 1:
            raise ValueError("Passage similarity must be between -1 and 1.")
        self.max_gap_seconds = max_gap_seconds
        self.min_similarity = min_similarity
        self._tracklets: dict[uuid.UUID, TrackletCandidate] = {}

    def update(
        self,
        candidate: TrackletCandidate,
        *,
        now: float,
    ) -> list[tuple[uuid.UUID, uuid.UUID, uuid.UUID]]:
        existing = self._tracklets.get(candidate.event_id)
        if existing is not None and existing.passage_id is not None:
            candidate = TrackletCandidate(
                **{
                    **candidate.__dict__,
                    "passage_id": existing.passage_id,
                }
            )
        self._tracklets[candidate.event_id] = candidate
        self.prune(now=now)

        possible_matches: list[
            tuple[float, float, str, str, uuid.UUID, uuid.UUID]
        ] = []
        candidates = sorted(
            self._tracklets.values(),
            key=lambda tracklet: str(tracklet.event_id),
        )
        for index, first in enumerate(candidates):
            if (
                not first.confirmed
                or first.passage_id is not None
                or first.embedding is None
                or first.road_end not in {"north", "south"}
            ):
                continue
            for second in candidates[index + 1:]:
                if (
                    not second.confirmed
                    or second.passage_id is not None
                    or second.embedding is None
                    or {first.road_end, second.road_end} != {"north", "south"}
                    or first.vehicle_class != second.vehicle_class
                ):
                    continue

                if first.last_seen_at <= second.first_seen_at:
                    source, destination = first, second
                elif second.last_seen_at <= first.first_seen_at:
                    source, destination = second, first
                else:
                    continue

                gap = destination.first_seen_at - source.last_seen_at
                if not source.closed or not 0 <= gap <= self.max_gap_seconds:
                    continue
                similarity = self._cosine_similarity(
                    source.embedding,
                    destination.embedding,
                )
                if similarity < self.min_similarity:
                    continue
                possible_matches.append(
                    (
                        -similarity,
                        gap,
                        str(source.event_id),
                        str(destination.event_id),
                        source.event_id,
                        destination.event_id,
                    )
                )

        matches: list[tuple[uuid.UUID, uuid.UUID, uuid.UUID]] = []
        paired: set[uuid.UUID] = set()
        for _, _, _, _, source_id, destination_id in sorted(possible_matches):
            if source_id in paired or destination_id in paired:
                continue
            passage_id = uuid.uuid4()
            self._tracklets[source_id] = TrackletCandidate(
                **{
                    **self._tracklets[source_id].__dict__,
                    "passage_id": passage_id,
                }
            )
            self._tracklets[destination_id] = TrackletCandidate(
                **{
                    **self._tracklets[destination_id].__dict__,
                    "passage_id": passage_id,
                }
            )
            paired.update((source_id, destination_id))
            matches.append((source_id, destination_id, passage_id))
        return matches

    def prune(self, *, now: float) -> None:
        retention = self.max_gap_seconds + 2.0
        expired = [
            event_id
            for event_id, tracklet in self._tracklets.items()
            if tracklet.closed and now - tracklet.last_seen_at > retention
        ]
        for event_id in expired:
            del self._tracklets[event_id]

    @staticmethod
    def _cosine_similarity(
        first: np.ndarray,
        second: np.ndarray,
    ) -> float:
        if first.shape != second.shape or first.size == 0:
            return -1.0
        if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
            return -1.0
        denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
        if denominator <= 1e-12:
            return -1.0
        return float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))


@dataclass
class _TrackEventState:
    event_id: uuid.UUID
    camera_id: int
    track_id: int
    road_end: str | None
    first_seen_at: float
    last_seen_at: float
    observations: int
    vehicle_class: str
    yolo_class_id: int
    yolo_class_name: str
    confidence: float
    embedding: np.ndarray | None = None
    embedding_count: int = 0
    passage_id: uuid.UUID | None = None
    closed: bool = False
    published: bool = False
    last_published: tuple[Any, ...] | None = None


class DetectionEventQueue:
    """Thread-safe in-memory outbox whose updates coalesce by source event ID."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending: dict[uuid.UUID, dict[str, Any]] = {}
        self._revisions: dict[uuid.UUID, int] = {}

    def publish(self, event: dict[str, Any]) -> None:
        event_id = uuid.UUID(str(event["source_event_id"]))
        with self._lock:
            revision = self._revisions.get(event_id, 0) + 1
            self._revisions[event_id] = revision
            self._pending[event_id] = {**event, "revision": revision}

    def pending(self, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0:
            raise ValueError("Pending event limit must be positive.")
        with self._lock:
            return [
                dict(event)
                for event in list(self._pending.values())[:limit]
            ]

    def acknowledge(self, acknowledgements: list[dict[str, Any]]) -> None:
        with self._lock:
            for acknowledgement in acknowledgements:
                event_id = uuid.UUID(str(acknowledgement["source_event_id"]))
                current = self._pending.get(event_id)
                if (
                    current is not None
                    and current["revision"] == acknowledgement["revision"]
                ):
                    del self._pending[event_id]


class TrackEventManager:
    """Build persistent event snapshots and join them through the passage matcher."""

    def __init__(
        self,
        event_queue: DetectionEventQueue | None = None,
        passage_matcher: PassageMatcher | None = None,
        *,
        track_retention_seconds: float = 1.5,
    ) -> None:
        self.event_queue = event_queue or DetectionEventQueue()
        self.passage_matcher = passage_matcher or PassageMatcher()
        self.track_retention_seconds = track_retention_seconds
        self._lock = threading.RLock()
        self._active_by_track: dict[tuple[int, int], uuid.UUID] = {}
        self._states_by_event: dict[uuid.UUID, _TrackEventState] = {}

    def observe(
        self,
        camera_id: int,
        road_end: str | None,
        detection: dict[str, Any],
        *,
        timestamp: float,
    ) -> str | None:
        if not isfinite(timestamp):
            raise ValueError("Track event timestamp must be finite.")
        track_id = int(detection["track_id"])
        key = (camera_id, track_id)
        with self._lock:
            event_id = self._active_by_track.get(key)
            state = self._states_by_event.get(event_id) if event_id else None
            if state is None:
                state = _TrackEventState(
                    event_id=uuid.uuid4(),
                    camera_id=camera_id,
                    track_id=track_id,
                    road_end=road_end,
                    first_seen_at=timestamp,
                    last_seen_at=timestamp,
                    observations=0,
                    vehicle_class=detection["vehicle_class"],
                    yolo_class_id=int(detection["yolo_class_id"]),
                    yolo_class_name=detection["yolo_class_name"],
                    confidence=float(detection["yolo_class_confidence"]),
                )
                self._states_by_event[state.event_id] = state
                self._active_by_track[key] = state.event_id

            state.road_end = road_end
            state.last_seen_at = timestamp
            state.observations += 1
            previous_class_id = state.yolo_class_id
            state.vehicle_class = detection["vehicle_class"]
            state.yolo_class_id = int(detection["yolo_class_id"])
            state.yolo_class_name = detection["yolo_class_name"]
            state.confidence = max(
                state.confidence
                if previous_class_id == state.yolo_class_id
                else 0.0,
                float(detection["yolo_class_confidence"]),
            )
            self._update_embedding(
                state,
                detection.get("_reid_embedding"),
            )

            if state.observations >= 2:
                state.published = True
                self._publish_if_changed(state)
            self._update_matcher(state, now=timestamp)
            self._expire_tracks(now=timestamp)
            return str(state.passage_id) if state.passage_id else None

    def needs_embedding(self, camera_id: int, track_id: int) -> bool:
        with self._lock:
            event_id = self._active_by_track.get((camera_id, track_id))
            state = self._states_by_event.get(event_id) if event_id else None
            return (
                state is not None
                and state.observations >= 1
                and state.embedding is None
            )

    def close_camera(self, camera_id: int, *, now: float) -> None:
        with self._lock:
            event_ids = [
                event_id
                for (active_camera_id, _), event_id in self._active_by_track.items()
                if active_camera_id == camera_id
            ]
            for event_id in event_ids:
                state = self._states_by_event[event_id]
                state.closed = True
                self._active_by_track.pop((state.camera_id, state.track_id), None)
                self._update_matcher(state, now=now)
            self.passage_matcher.prune(now=now)

    def advance(self, *, now: float) -> None:
        if not isfinite(now):
            raise ValueError("Track event timestamp must be finite.")
        with self._lock:
            self._expire_tracks(now=now)
            self.passage_matcher.prune(now=now)
            expiration = (
                self.passage_matcher.max_gap_seconds
                + self.track_retention_seconds
                + 2.0
            )
            expired = [
                event_id
                for event_id, state in self._states_by_event.items()
                if state.closed and now - state.last_seen_at > expiration
            ]
            for event_id in expired:
                self._states_by_event.pop(event_id, None)

    def pending_events(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.event_queue.pending(limit)

    def acknowledge_events(self, acknowledgements: list[dict[str, Any]]) -> None:
        self.event_queue.acknowledge(acknowledgements)

    def _expire_tracks(self, *, now: float) -> None:
        expired: list[uuid.UUID] = []
        for event_id in self._active_by_track.values():
            state = self._states_by_event[event_id]
            if now - state.last_seen_at > self.track_retention_seconds:
                state.closed = True
                expired.append(event_id)
        for event_id in expired:
            state = self._states_by_event[event_id]
            self._active_by_track.pop((state.camera_id, state.track_id), None)
            self._update_matcher(state, now=now)

    def _update_matcher(self, state: _TrackEventState, *, now: float) -> None:
        candidate = TrackletCandidate(
            event_id=state.event_id,
            camera_id=state.camera_id,
            road_end=state.road_end,
            first_seen_at=state.first_seen_at,
            last_seen_at=state.last_seen_at,
            vehicle_class=state.vehicle_class,
            embedding=state.embedding,
            confirmed=state.published,
            closed=state.closed,
            passage_id=state.passage_id,
        )
        matches = self.passage_matcher.update(candidate, now=now)
        for first_id, second_id, passage_id in matches:
            for event_id in (first_id, second_id):
                matched_state = self._states_by_event.get(event_id)
                if matched_state is not None:
                    matched_state.passage_id = passage_id
                    if matched_state.published:
                        self._publish_if_changed(matched_state)

    def _publish_if_changed(self, state: _TrackEventState) -> None:
        published = (
            state.road_end,
            state.vehicle_class,
            state.yolo_class_id,
            state.yolo_class_name,
            state.confidence,
            state.passage_id,
        )
        if state.last_published == published:
            return
        self.event_queue.publish(
            {
                "source_event_id": state.event_id,
                "camera_id": state.camera_id,
                "track_id": state.track_id,
                "road_end": state.road_end,
                "passage_id": state.passage_id,
                "class_code": state.vehicle_class,
                "yolo_class_id": state.yolo_class_id,
                "yolo_class_name": state.yolo_class_name,
                "confidence": state.confidence,
                "detected_at": datetime.fromtimestamp(
                    state.first_seen_at,
                    timezone.utc,
                ),
            }
        )
        state.last_published = published

    @staticmethod
    def _update_embedding(
        state: _TrackEventState,
        raw_embedding: Any,
    ) -> None:
        if raw_embedding is None:
            return
        embedding = np.asarray(raw_embedding, dtype=np.float32).reshape(-1)
        if embedding.size == 0 or not np.all(np.isfinite(embedding)):
            return
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-12:
            return
        embedding = embedding / norm
        if state.embedding is not None and state.embedding.shape != embedding.shape:
            state.embedding = None
            state.embedding_count = 0
        if state.embedding is None:
            state.embedding = embedding
        else:
            state.embedding = (
                state.embedding * state.embedding_count + embedding
            ) / (state.embedding_count + 1)
            state.embedding /= max(float(np.linalg.norm(state.embedding)), 1e-12)
        state.embedding_count += 1
