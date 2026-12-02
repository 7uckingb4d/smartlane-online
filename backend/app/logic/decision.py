"""In-memory traffic decisions and recent live detections."""

from __future__ import annotations

from math import ceil
from threading import RLock
from time import time
from typing import Any, ContextManager


class DecisionModule:
    """Cache traffic configuration and evaluate virtual signal states."""

    MAX_RECENT_DETECTIONS = 10
    DEFAULT_CLEARANCE_SECONDS = 45
    ENDS = ("north", "south")
    UNAVAILABLE_MESSAGE = (
        "Decision configuration is unavailable. Restart the backend after "
        "database connectivity has been restored."
    )

    def __init__(
        self,
        vehicle_classes: list[dict[str, Any]],
        pairing_rules: list[dict[str, Any]],
        *,
        unavailable_error: str | None = None,
    ) -> None:
        self.vehicle_classes = {
            row["class_code"]: dict(row) for row in vehicle_classes
        }
        self._vehicle_classes_by_id = {
            row["class_id"]: dict(row) for row in vehicle_classes
        }
        self.pairing_rules = self._pairing_map(pairing_rules)
        self.unavailable_error = unavailable_error
        # Signal timing from system_settings (see apply_settings).
        self.clearance_seconds = self.DEFAULT_CLEARANCE_SECONDS
        self.min_green_seconds: int | None = None
        self.max_green_seconds: int | None = None
        self.emergency_hold_seconds: int | None = None
        self._camera_ids_by_end: dict[str, int | None] = {
            "north": None,
            "south": None,
        }
        self._camera_status_by_end: dict[str, str | None] = {
            "north": None,
            "south": None,
        }
        self._end_labels = {"north": "North End", "south": "South End"}
        self._camera_names: dict[str, str | None] = {
            "north": None,
            "south": None,
        }
        self._camera_slot_error = "Road-end camera assignments have not been loaded."
        self._recent_detections: list[dict[str, Any]] = []
        self._active_tracks: dict[int, set[int]] = {}
        self._next_detection_id = 1
        self._green_ends: set[str] = {"north"}
        self._last_valid_green_ends: set[str] = {"north"}
        self._previous_presence = {"north": False, "south": False}
        self._previous_track_sets: dict[str, set[tuple[Any, str]]] = {
            "north": set(),
            "south": set(),
        }
        self._queue_counts_by_end = {"north": 0, "south": 0}
        self._clearance_until: dict[str, float] = {}
        self._tie_active = False
        self._last_tie_winner: str | None = None
        self._lock = RLock()

    @classmethod
    def load(
        cls,
        connection: Any,
        cursor: Any,
        database_lock: ContextManager[Any],
    ) -> DecisionModule:
        """Read vehicle classes, pairing rules, and road-end camera slots."""
        if connection is None or cursor is None:
            raise RuntimeError("The database connection is unavailable.")

        try:
            with database_lock:
                cursor.execute(
                    "SELECT class_id, class_code, class_label, priority "
                    "FROM vehicle_classes ORDER BY class_id"
                )
                vehicle_classes = [dict(row) for row in cursor.fetchall()]
                cursor.execute(
                    "SELECT rule_id, class_a_id, class_b_id, allowed "
                    "FROM pairing_rules ORDER BY rule_id"
                )
                pairing_rules = [dict(row) for row in cursor.fetchall()]
                cursor.execute(
                    "SELECT road_ends.road_end_id AS slot_id, "
                    "road_ends.label AS region, camera_assignments.camera_id, "
                    "cameras.camera_name, cameras.status AS camera_status "
                    "FROM road_ends "
                    "LEFT JOIN camera_assignments "
                    "ON camera_assignments.road_end_id = road_ends.road_end_id "
                    "LEFT JOIN cameras "
                    "ON cameras.camera_id = camera_assignments.camera_id "
                    "ORDER BY road_ends.road_end_id"
                )
                camera_slots = [dict(row) for row in cursor.fetchall()]
                cursor.execute(
                    "SELECT setting_key, setting_value FROM system_settings"
                )
                settings = {
                    row["setting_key"]: row["setting_value"]
                    for row in cursor.fetchall()
                }
                connection.commit()
        except Exception:
            connection.rollback()
            raise

        if not vehicle_classes:
            raise RuntimeError("The vehicle_classes table contains no classes.")

        module = cls(vehicle_classes, pairing_rules)
        module.apply_settings(settings)
        module.update_camera_slots(camera_slots)
        return module

    def apply_settings(self, settings: dict[str, str]) -> None:
        """Apply signal-timing settings (system_settings key -> text value)."""

        def read(key: str) -> int | None:
            try:
                return int(settings[key])
            except (KeyError, ValueError):
                return None

        with self._lock:
            clearance = read("red_clearance_s")
            if clearance is not None:
                self.clearance_seconds = clearance
            self.min_green_seconds = read("min_green_s")
            self.max_green_seconds = read("max_green_s")
            self.emergency_hold_seconds = read("emergency_hold_s")

    def update_pairing_rules(self, pairing_rules: list[dict[str, Any]]) -> None:
        """Replace the in-memory pairing rules after they were saved."""
        with self._lock:
            self.pairing_rules = self._pairing_map(pairing_rules)

    @staticmethod
    def _pairing_map(
        pairing_rules: list[dict[str, Any]],
    ) -> dict[tuple[int, int], bool]:
        """Index rules both ways so a pair matches whichever end holds which class."""
        rules: dict[tuple[int, int], bool] = {}
        for row in pairing_rules:
            rules[(row["class_a_id"], row["class_b_id"])] = row["allowed"]
            rules[(row["class_b_id"], row["class_a_id"])] = row["allowed"]
        return rules

    @classmethod
    def unavailable(cls) -> DecisionModule:
        """Create an explicitly unavailable module without retrying its load."""
        return cls([], [], unavailable_error=cls.UNAVAILABLE_MESSAGE)

    @property
    def is_available(self) -> bool:
        return self.unavailable_error is None

    def update_camera_slots(self, slots: list[dict[str, Any]]) -> None:
        """Refresh the North/South camera mapping from persisted slot records."""
        with self._lock:
            camera_ids: dict[str, int | None] = {"north": None, "south": None}
            camera_statuses: dict[str, str | None] = {
                "north": None,
                "south": None,
            }
            labels = {"north": "North End", "south": "South End"}
            camera_names: dict[str, str | None] = {"north": None, "south": None}
            seen = {"north": False, "south": False}
            error: str | None = None

            for slot in slots:
                region = str(slot.get("region") or "").strip()
                normalized = region.casefold()
                end = (
                    "north" if "north" in normalized
                    else "south" if "south" in normalized
                    else None
                )
                if end is None:
                    continue
                if seen[end]:
                    error = f"More than one camera slot is configured for {region}."
                    continue

                seen[end] = True
                labels[end] = region or labels[end]
                camera_ids[end] = slot.get("camera_id")
                camera_names[end] = slot.get("camera_name")
                camera_statuses[end] = slot.get("status", slot.get("camera_status"))

            if error is None:
                for end in self.ENDS:
                    if not seen[end]:
                        error = f"The {end.title()} road-end camera slot is missing."
                        break
                    if camera_ids[end] is None:
                        error = f"No camera is assigned to the {end.title()} road end."
                        break

            if (
                error is None
                and camera_ids["north"] == camera_ids["south"]
            ):
                error = "The same camera cannot serve both road ends."

            if camera_ids != self._camera_ids_by_end:
                self._previous_presence = {"north": False, "south": False}
                self._previous_track_sets = {"north": set(), "south": set()}
                self._clearance_until.clear()
                self._tie_active = False
            self._camera_ids_by_end = camera_ids
            self._camera_status_by_end = camera_statuses
            self._end_labels = labels
            self._camera_names = camera_names
            self._camera_slot_error = error or ""

    def update_inference_status(
        self,
        inference_status: dict[str, Any],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Collect recent tracks and evaluate the current virtual signal state."""
        if not self.is_available:
            traffic_control = self._unavailable_traffic_control(
                self.unavailable_error or self.UNAVAILABLE_MESSAGE,
            )
            return {
                "live_detections": [],
                "decision_feed_available": False,
                "decision_feed_error": self.unavailable_error,
                "traffic_control": traffic_control,
            }

        now = time() if now is None else now
        with self._lock:
            camera_results = inference_status.get("camera_results", {})
            self._queue_counts_by_end = {
                end: self._queue_count_for_end(camera_results, end)
                for end in self.ENDS
            }
            for result in camera_results.values():
                camera_id = result["camera_id"]
                detections = (
                    result["detections"] if result["status"] == "ok" else []
                )
                previous_tracks = self._active_tracks.get(camera_id, set())
                current_tracks: set[int] = set()
                timestamp = result["timestamp"]

                for detection in detections:
                    track_id = detection["track_id"]
                    is_new_track = (
                        track_id not in current_tracks
                        and track_id not in previous_tracks
                    )
                    current_tracks.add(track_id)
                    if not is_new_track or timestamp is None:
                        continue

                    self._recent_detections.append(
                        {
                            "detection_id": self._next_detection_id,
                            "camera_id": camera_id,
                            "timestamp": timestamp,
                            "class_code": detection["vehicle_class"],
                            "class_name": detection["class_name"],
                            "confidence": detection["confidence"],
                        }
                    )
                    self._next_detection_id += 1

                self._active_tracks[camera_id] = current_tracks

            self._recent_detections.sort(
                key=lambda detection: (
                    detection["timestamp"],
                    detection["detection_id"],
                ),
                reverse=True,
            )
            del self._recent_detections[self.MAX_RECENT_DETECTIONS:]

            health_error = self._camera_health_error(inference_status)
            if health_error is not None:
                traffic_control = self._unavailable_traffic_control(health_error)
                green_ends: set[str] = set()
            else:
                active, detection_error = self._active_detections(camera_results)
                if detection_error is not None:
                    traffic_control = self._unavailable_traffic_control(
                        detection_error,
                    )
                    green_ends = set()
                else:
                    green_ends, reason, pairing = self._evaluate(
                        active,
                        now,
                    )
                    traffic_control = self._traffic_control(
                        green_ends,
                        active,
                        reason,
                        pairing,
                        now,
                    )

            recent_detections = []
            for detection in self._recent_detections:
                item = dict(detection)
                end = self._end_for_camera(item["camera_id"])
                item["decision"] = (
                    "Go"
                    if end in green_ends and traffic_control["automatic_available"]
                    else "Wait"
                )
                recent_detections.append(item)

            return {
                "live_detections": recent_detections,
                "decision_feed_available": True,
                "decision_feed_error": None,
                "traffic_control": traffic_control,
            }

    def _camera_health_error(
        self,
        inference_status: dict[str, Any],
    ) -> str | None:
        if self._camera_slot_error:
            return self._camera_slot_error

        camera_results = inference_status.get("camera_results", {})
        for end in self.ENDS:
            camera_id = self._camera_ids_by_end[end]
            if self._camera_status_by_end[end] == "FAULT":
                return f"{self._end_labels[end]} camera {camera_id} is currently at fault."

            result = camera_results.get(str(camera_id))
            if result is None:
                result = camera_results.get(camera_id)
            if result is not None and result.get("status") == "error":
                detail = result.get("error")
                suffix = f": {detail}" if detail else "."
                return (
                    f"{self._end_labels[end]} camera {camera_id} is currently "
                    "at fault"
                    f"{suffix}"
                )

        return None

    def _active_detections(
        self,
        camera_results: dict[str | int, Any],
    ) -> tuple[dict[str, list[dict[str, Any]]], str | None]:
        active: dict[str, list[dict[str, Any]]] = {
            "north": [],
            "south": [],
        }
        for end in self.ENDS:
            camera_id = self._camera_ids_by_end[end]
            if camera_id is None:
                continue
            result = camera_results.get(str(camera_id))
            if result is None:
                result = camera_results.get(camera_id)
            if result is None:
                continue
            if result.get("status") != "ok":
                continue
            for detection in result["detections"]:
                class_code = detection.get("vehicle_class")
                vehicle_class = self.vehicle_classes.get(class_code)
                if vehicle_class is None:
                    return active, (
                        f"Detected vehicle class {class_code!r} has no configured "
                        "traffic priority. Automatic signals are paused."
                    )
                active[end].append(
                    {
                        "class_code": class_code,
                        "class_id": vehicle_class["class_id"],
                        "class_label": vehicle_class["class_label"],
                        "priority": vehicle_class["priority"],
                        "track_id": detection.get("track_id"),
                    }
                )
        return active, None

    def _evaluate(
        self,
        active: dict[str, list[dict[str, Any]]],
        now: float,
    ) -> tuple[set[str], str, str]:
        present = {end: bool(active[end]) for end in self.ENDS}
        track_sets = {
            end: {
                (vehicle["track_id"], vehicle["class_code"])
                for vehicle in active[end]
            }
            for end in self.ENDS
        }
        new_vehicle_detected = any(
            track_sets[end] - self._previous_track_sets[end]
            for end in self.ENDS
        )
        for end in self.ENDS:
            if (
                end in self._green_ends
                and self._previous_presence[end]
                and not present[end]
            ):
                self._clearance_until[end] = now + self.clearance_seconds
            if present[end]:
                self._clearance_until.pop(end, None)
            if (
                end in self._clearance_until
                and self._clearance_until[end] <= now
            ):
                del self._clearance_until[end]

        self._previous_presence = present
        self._previous_track_sets = track_sets
        requested, reason, pairing, is_allowed_pair = self._requested_grant(active)

        if is_allowed_pair:
            self._clearance_until.clear()
            self._green_ends = {"north", "south"}
            self._last_valid_green_ends = set(self._green_ends)
            return set(self._green_ends), reason, pairing

        if self._clearance_until:
            if not any(present.values()):
                return set(self._green_ends), (
                    "Clearance window active; retaining the current grant."
                ), pairing
            active_ends = {end for end in self.ENDS if present[end]}
            if (
                not new_vehicle_detected
                and active_ends.issubset(self._green_ends)
                and not (present["north"] and present["south"])
            ):
                return set(self._green_ends), (
                    "Clearance window active; retaining the current grant."
                ), pairing
            self._green_ends = set()
            return set(), (
                "Incompatible arrivals are waiting for the active clearance "
                "window to expire."
            ), pairing

        if requested:
            self._green_ends = set(requested)
            self._last_valid_green_ends = set(requested)
            return set(requested), reason, pairing

        self._green_ends = set(self._last_valid_green_ends)
        return set(self._green_ends), (
            "No active detections; retaining the last valid grant."
        ), "No active pairing"

    def _requested_grant(
        self,
        active: dict[str, list[dict[str, Any]]],
    ) -> tuple[set[str], str, str, bool]:
        north = active["north"]
        south = active["south"]

        if north and south:
            pairing = self._pairing_label(north, south)
            if all(
                self.pairing_rules.get(
                    (north_detection["class_id"], south_detection["class_id"]),
                    False,
                )
                for north_detection in north
                for south_detection in south
            ):
                self._tie_active = False
                return (
                    {"north", "south"},
                    "Both ends have detections with an explicitly allowed pairing.",
                    pairing,
                    True,
                )

            north_priority = max(vehicle["priority"] for vehicle in north)
            south_priority = max(vehicle["priority"] for vehicle in south)
            if north_priority > south_priority:
                winner = "north"
                self._tie_active = False
                reason = "North has the higher-priority detected vehicle."
            elif south_priority > north_priority:
                winner = "south"
                self._tie_active = False
                reason = "South has the higher-priority detected vehicle."
            else:
                if not self._tie_active:
                    winner = (
                        "south" if self._last_tie_winner == "north" else "north"
                    )
                    self._last_tie_winner = winner
                    self._tie_active = True
                else:
                    winner = self._last_tie_winner or "north"
                reason = (
                    f"Equal-priority conflict; {winner.title()} wins this "
                    "alternating tie."
                )
            return {winner}, reason, f"Pairing not allowed: {pairing}", False

        self._tie_active = False
        if north:
            return {"north"}, "Only North has active detections.", (
                "No opposing traffic"
            ), False
        if south:
            return {"south"}, "Only South has active detections.", (
                "No opposing traffic"
            ), False
        return set(), "No active detections.", "No active pairing", False

    @staticmethod
    def _pairing_label(
        north: list[dict[str, Any]],
        south: list[dict[str, Any]],
    ) -> str:
        north_classes = sorted({vehicle["class_code"] for vehicle in north})
        south_classes = sorted({vehicle["class_code"] for vehicle in south})
        return f"{' / '.join(north_classes)} + {' / '.join(south_classes)}"

    def _traffic_control(
        self,
        green_ends: set[str],
        active: dict[str, list[dict[str, Any]]],
        reason: str,
        pairing: str,
        now: float,
    ) -> dict[str, Any]:
        remaining = [
            max(0.0, expiry - now)
            for expiry in self._clearance_until.values()
        ]
        seconds = ceil(min(remaining)) if remaining else None
        progress = (
            round(
                (self.clearance_seconds - min(remaining))
                / self.clearance_seconds
                * 100
            )
            if remaining
            else 0
        )
        return {
            "automatic_available": True,
            "warning": None,
            "signals": [
                {
                    "end": end,
                    "label": self._signal_label(end),
                    "camera_id": self._camera_ids_by_end[end],
                    "light": "green" if end in green_ends else "red",
                    "decision": "Go" if end in green_ends else "Wait",
                    "waiting_counts": self._waiting_counts(active[end]),
                }
                for end in self.ENDS
            ],
            "direction": self._direction(green_ends),
            "pairing": pairing,
            "reason": reason,
            "next_change_seconds": seconds,
            "progress": max(0, min(100, progress)),
        }

    def _unavailable_traffic_control(self, warning: str) -> dict[str, Any]:
        return {
            "automatic_available": False,
            "warning": (
                f"Automatic signal control is paused: {warning} "
                "Manual Override is recommended."
            ),
            "signals": [
                {
                    "end": end,
                    "label": self._signal_label(end),
                    "camera_id": self._camera_ids_by_end[end],
                    "light": "red",
                    "decision": "Wait",
                    "waiting_counts": {},
                }
                for end in self.ENDS
            ],
            "direction": "Both ends Wait",
            "pairing": "Unavailable",
            "reason": warning,
            "next_change_seconds": None,
            "progress": 0,
        }

    @staticmethod
    def _waiting_counts(detections: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for detection in detections:
            class_code = detection["class_code"]
            counts[class_code] = counts.get(class_code, 0) + 1
        return counts

    @staticmethod
    def _direction(green_ends: set[str]) -> str:
        if green_ends == {"north", "south"}:
            return "North ↔ South"
        if green_ends == {"north"}:
            return "North → South"
        if green_ends == {"south"}:
            return "South → North"
        return "Both ends Wait"

    def _end_for_camera(self, camera_id: int) -> str | None:
        return next(
            (
                end
                for end, assigned_camera_id in self._camera_ids_by_end.items()
                if assigned_camera_id == camera_id
            ),
            None,
        )

    def current_queue_counts(self) -> tuple[int, int]:
        """Return the last observed North/South detection counts."""
        with self._lock:
            return (
                self._queue_counts_by_end["north"],
                self._queue_counts_by_end["south"],
            )

    def road_ends_by_camera(self) -> dict[int, str]:
        """Return the configured road end for each assigned camera."""
        with self._lock:
            return {
                camera_id: end
                for end, camera_id in self._camera_ids_by_end.items()
                if camera_id is not None
            }

    def _queue_count_for_end(
        self,
        camera_results: dict[str | int, Any],
        end: str,
    ) -> int:
        camera_id = self._camera_ids_by_end[end]
        if camera_id is None:
            return 0
        result = camera_results.get(str(camera_id))
        if result is None:
            result = camera_results.get(camera_id)
        if result is None or result.get("status") != "ok":
            return 0
        return len(result["detections"])

    def _signal_label(self, end: str) -> str:
        camera_name = self._camera_names[end]
        if camera_name:
            return f"{camera_name} · {self._end_labels[end]}"
        return self._end_labels[end]
