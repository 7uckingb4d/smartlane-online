"""Capture completed vehicle waits from live detection and signal snapshots."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, ContextManager, Protocol
from uuid import uuid4

from loguru import logger

from ..logic.decision import DecisionModule
from ..logic.signal_controller import SignalController


class VehicleWaitClient(Protocol):
    async def get_inference_status(self) -> dict[str, Any]:
        ...


class VehicleWaitTracker:
    """Track detections until their road end receives a green signal."""

    def __init__(self) -> None:
        self._observed: dict[tuple[int, int], str] = {}
        self._waits: dict[tuple[int, int], dict[str, Any]] = {}
        self._primed_cameras: set[int] = set()

    def reset(self) -> None:
        self._observed.clear()
        self._primed_cameras.clear()
        self._waits = {
            key: wait
            for key, wait in self._waits.items()
            if wait["granted_at"] is not None
        }

    def observe(
        self,
        inference_status: dict[str, Any],
        traffic_control: dict[str, Any],
        road_ends_by_camera: dict[int, str],
        *,
        observed_at: datetime,
    ) -> list[dict[str, Any]]:
        if not traffic_control.get("automatic_available", False):
            self.reset()
            return []

        green_ends = {
            signal["end"]
            for signal in traffic_control.get("signals", [])
            if signal["light"] == "green"
        }
        completed: list[dict[str, Any]] = []
        seen_now: set[tuple[int, int]] = set()
        clear_cameras: set[int] = set()

        for result in inference_status.get("camera_results", {}).values():
            camera_id = result["camera_id"]
            if result["status"] != "ok":
                continue
            clear_cameras.add(camera_id)
            end = road_ends_by_camera.get(camera_id)
            timestamp = result.get("timestamp")
            if end is None or timestamp is None:
                continue
            was_primed = camera_id in self._primed_cameras
            self._primed_cameras.add(camera_id)

            arrived_at = datetime.fromtimestamp(timestamp, timezone.utc).replace(
                tzinfo=None,
            )
            for detection in result["detections"]:
                key = (camera_id, detection["track_id"])
                seen_now.add(key)
                existing_wait = self._waits.get(key)
                if (
                    existing_wait is not None
                    and existing_wait["granted_at"] is not None
                ):
                    self._observed[key] = end
                    continue
                previous_end = self._observed.get(key)
                if previous_end is not None and previous_end != end:
                    self._waits.pop(key, None)
                    self._observed[key] = end
                    continue

                if previous_end is None:
                    self._observed[key] = end
                    if not was_primed:
                        continue
                    self._waits[key] = {
                        "wait_id": uuid4(),
                        "camera_id": camera_id,
                        "track_id": detection["track_id"],
                        "road_end": end,
                        "arrived_at": arrived_at,
                        "granted_at": arrived_at if end in green_ends else None,
                    }

                wait = self._waits.get(key)
                if wait is None:
                    continue
                if wait["granted_at"] is None and end in green_ends:
                    wait["granted_at"] = observed_at.astimezone(
                        timezone.utc,
                    ).replace(tzinfo=None)
                if wait["granted_at"] is not None:
                    completed.append(dict(wait))

        for key in list(self._observed):
            if key[0] in clear_cameras and key not in seen_now:
                wait = self._waits.get(key)
                if wait is not None and wait["granted_at"] is not None:
                    continue
                self._observed.pop(key, None)
                self._waits.pop(key, None)

        completed_ids = {wait["wait_id"] for wait in completed}
        completed.extend(
            dict(wait)
            for wait in self._waits.values()
            if wait["granted_at"] is not None
            and wait["wait_id"] not in completed_ids
        )
        return completed

    def acknowledge(self, completed: list[dict[str, Any]]) -> None:
        """Forget completed waits only after their rows have been committed."""
        for item in completed:
            key = (item["camera_id"], item["track_id"])
            wait = self._waits.get(key)
            if wait is not None and wait["wait_id"] == item["wait_id"]:
                self._waits.pop(key, None)


class VehicleWaitRepository:
    """Persist completed waits for report aggregation."""

    def __init__(
        self,
        connection: Any,
        cursor: Any,
        database_lock: ContextManager[Any],
    ) -> None:
        self._connection = connection
        self._cursor = cursor
        self._database_lock = database_lock

    def persist(self, waits: list[dict[str, Any]]) -> None:
        if not waits:
            return
        if self._connection is None or self._cursor is None:
            raise RuntimeError("The vehicle-wait database is unavailable.")

        with self._database_lock:
            try:
                for wait in waits:
                    granted_at = wait["granted_at"]
                    seconds = max(
                        0.0,
                        (granted_at - wait["arrived_at"]).total_seconds(),
                    )
                    self._cursor.execute(
                        "INSERT INTO vehicle_waits "
                        "(wait_id, camera_id, track_id, road_end, arrived_at, "
                        "granted_at, wait_seconds) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                        "ON CONFLICT (wait_id) DO NOTHING",
                        (
                            str(wait["wait_id"]),
                            wait["camera_id"],
                            wait["track_id"],
                            wait["road_end"],
                            wait["arrived_at"],
                            granted_at,
                            seconds,
                        ),
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise


class VehicleWaitConsumer:
    """Poll live traffic state independently of browser requests."""

    def __init__(
        self,
        client: VehicleWaitClient,
        decision_module: DecisionModule,
        signal_controller: SignalController,
        tracker: VehicleWaitTracker,
        repository: VehicleWaitRepository,
        *,
        interval_seconds: float = 1.0,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("Vehicle-wait poll interval must be positive.")
        self.client = client
        self.decision_module = decision_module
        self.signal_controller = signal_controller
        self.tracker = tracker
        self.repository = repository
        self.interval_seconds = interval_seconds

    async def run(self) -> None:
        while True:
            try:
                await self.consume_once()
            except Exception:
                logger.exception("Vehicle-wait capture failed; it will retry.")
            await asyncio.sleep(self.interval_seconds)

    async def consume_once(self) -> int:
        inference_status = await self.client.get_inference_status()
        observed_at = datetime.now(timezone.utc)
        decision = self.decision_module.update_inference_status(
            inference_status,
            now=observed_at.timestamp(),
        )
        response = self.signal_controller.apply_to_inference_response(
            {**inference_status, **decision},
            now=observed_at.timestamp(),
        )
        if not response["decision_feed_available"]:
            self.tracker.reset()
            return 0

        completed = self.tracker.observe(
            inference_status,
            response["traffic_control"],
            self.decision_module.road_ends_by_camera(),
            observed_at=observed_at,
        )
        self.repository.persist(completed)
        self.tracker.acknowledge(completed)
        return len(completed)
