"""Timed manual control for the virtual traffic signals."""

from __future__ import annotations

from datetime import datetime, timezone
from math import ceil
from threading import RLock
from time import time
from typing import Any, Callable, ContextManager

from loguru import logger


class SignalControllerError(RuntimeError):
    """Base error for manual signal control failures."""


class SignalControllerUnavailable(SignalControllerError):
    """Raised when a manual action cannot be persisted."""


class SignalController:
    """Manage process-local manual signal state and persist its transitions."""

    ACTIONS: dict[str, tuple[str, str, str, str]] = {
        "FORCE_A": (
            "GREEN",
            "RED",
            "MANUAL",
            "Allow A · North → South",
        ),
        "FORCE_B": (
            "RED",
            "GREEN",
            "MANUAL",
            "Allow B · South → North",
        ),
        "ALL_RED": (
            "RED",
            "RED",
            "MANUAL",
            "Stop Both",
        ),
        "EMERGENCY_CLEAR": (
            "RED",
            "RED",
            "EMERGENCY",
            "Emergency clear",
        ),
    }

    def __init__(
        self,
        connection: Any | None,
        cursor: Any | None,
        database_lock: ContextManager[Any],
        queue_counts_provider: Callable[[], tuple[int, int]] | None = None,
    ) -> None:
        self._connection = connection
        self._cursor = cursor
        self._database_lock = database_lock
        self._queue_counts_provider = queue_counts_provider
        self._lock = RLock()
        self._active_override: dict[str, Any] | None = None
        self._recovered = False

    def get_state(self, *, now: float | None = None) -> dict[str, Any]:
        """Return the active mode and expire timed overrides when due."""
        current_time = time() if now is None else now
        with self._lock:
            self._recover_open_overrides(current_time)
            self._expire_if_due(current_time)
            return self._state_at(current_time)

    def apply_action(
        self,
        action: str,
        timeout_minutes: int,
        user_id: Any,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Persist and apply a timed manual signal action."""
        if action not in self.ACTIONS:
            raise ValueError(f"Unsupported signal override action: {action}")
        if not 1 <= timeout_minutes <= 5:
            raise ValueError("Manual timeout must be from 1 through 5 minutes.")

        current_time = time() if now is None else now
        signal_a, signal_b, mode, reason = self.ACTIONS[action]
        timeout_seconds = timeout_minutes * 60
        expires_at = current_time + timeout_seconds

        with self._lock:
            self._recover_open_overrides(current_time)
            self._expire_if_due(current_time)
            connection, cursor = self._require_database()
            started_at = self._database_timestamp(current_time)
            queue_a, queue_b = (
                self._queue_counts_provider()
                if self._queue_counts_provider is not None
                else (0, 0)
            )
            try:
                with self._database_lock:
                    self._close_signal_log(cursor, started_at)
                    cursor.execute(
                        "INSERT INTO signal_logs "
                        "(signal_a, signal_b, mode, reason, queue_a, queue_b, "
                        "started_at, triggered_by) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                        "RETURNING log_id",
                        (
                            signal_a,
                            signal_b,
                            mode,
                            reason,
                            queue_a,
                            queue_b,
                            started_at,
                            user_id,
                        ),
                    )
                    signal_row = cursor.fetchone()
                    if signal_row is None:
                        raise SignalControllerError(
                            "The signal log insert did not return a log ID."
                        )
                    signal_id = signal_row["log_id"]
                    cursor.execute(
                        "INSERT INTO override_logs (user_id, action, signal_id) "
                        "VALUES (%s, %s, %s) RETURNING override_id",
                        (user_id, action, signal_id),
                    )
                    override_row = cursor.fetchone()
                    if override_row is None:
                        raise SignalControllerError(
                            "The override log insert did not return an override ID."
                        )
                    if mode == "EMERGENCY":
                        self._record_emergency_event(cursor, signal_id)
                    connection.commit()
            except Exception as error:
                connection.rollback()
                logger.exception("Could not persist a manual signal override.")
                raise SignalControllerUnavailable(
                    "Could not save the manual signal command."
                ) from error

            self._active_override = {
                "mode": mode,
                "action": action,
                "signal_a": signal_a,
                "signal_b": signal_b,
                "reason": reason,
                "started_at": current_time,
                "expires_at": expires_at,
                "timeout_seconds": timeout_seconds,
                "signal_id": signal_id,
                "override_id": override_row["override_id"],
            }
            return self._state_at(current_time)

    def return_to_automatic(
        self,
        user_id: Any,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """End manual control immediately and record the user's return action."""
        current_time = time() if now is None else now
        with self._lock:
            self._recover_open_overrides(current_time)
            self._expire_if_due(current_time)
            if self._active_override is not None:
                self._end_active_override(
                    current_time,
                    auto_reverted=False,
                    user_id=user_id,
                )
            return self._state_at(current_time)

    def apply_to_inference_response(
        self,
        response: dict[str, Any],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Overlay a current manual command on automatic signal output."""
        state = self.get_state(now=now)
        traffic_control = response["traffic_control"]
        traffic_control.update(
            {
                "mode": state["mode"],
                "action": state["action"],
                "expires_at": state["expires_at"],
                "remaining_seconds": state["remaining_seconds"],
            }
        )
        if state["mode"] == "AUTO":
            return response

        green_ends = {
            end
            for end, signal in (
                ("north", state["signal_a"]),
                ("south", state["signal_b"]),
            )
            if signal == "GREEN"
        }
        for signal in traffic_control["signals"]:
            is_green = signal["end"] in green_ends
            signal["light"] = "green" if is_green else "red"
            signal["decision"] = "Go" if is_green else "Wait"

        traffic_control["direction"] = self._direction(green_ends)
        traffic_control["pairing"] = "Manual signal control"
        traffic_control["reason"] = state["reason"]
        traffic_control["next_change_seconds"] = state["remaining_seconds"]
        timeout_seconds = state["timeout_seconds"]
        elapsed = timeout_seconds - state["remaining_seconds"]
        traffic_control["progress"] = max(
            0,
            min(100, round(elapsed / timeout_seconds * 100)),
        )

        decisions_by_camera = {
            signal["camera_id"]: signal["decision"]
            for signal in traffic_control["signals"]
            if signal["camera_id"] is not None
        }
        for detection in response.get("live_detections", []):
            detection["decision"] = decisions_by_camera.get(
                detection["camera_id"],
                "Wait",
            )
        return response

    def _expire_if_due(self, now: float) -> None:
        if (
            self._active_override is not None
            and self._active_override["expires_at"] <= now
        ):
            self._end_active_override(now, auto_reverted=True)

    def _recover_open_overrides(self, now: float) -> None:
        if self._recovered:
            return
        if self._connection is None or self._cursor is None:
            self._recovered = True
            return

        connection, cursor = self._require_database()
        recovered_at = self._database_timestamp(now)
        try:
            with self._database_lock:
                cursor.execute(
                    "UPDATE emergency_events SET hold_seconds = GREATEST(0, "
                    "ROUND(EXTRACT(EPOCH FROM (%s - signal_logs.started_at))))::int "
                    "FROM signal_logs "
                    "WHERE emergency_events.signal_id = signal_logs.log_id "
                    "AND signal_logs.ended_at IS NULL "
                    "AND signal_logs.mode = 'EMERGENCY' "
                    "AND emergency_events.hold_seconds IS NULL",
                    (recovered_at,),
                )
                cursor.execute(
                    "UPDATE override_logs SET auto_reverted = TRUE "
                    "WHERE signal_id IN ("
                    "SELECT log_id FROM signal_logs "
                    "WHERE ended_at IS NULL AND mode IN ('MANUAL', 'EMERGENCY')"
                    ")"
                )
                cursor.execute(
                    "UPDATE signal_logs SET ended_at = %s "
                    "WHERE ended_at IS NULL AND mode IN ('MANUAL', 'EMERGENCY')",
                    (recovered_at,),
                )
                connection.commit()
        except Exception as error:
            connection.rollback()
            logger.exception("Could not recover open signal overrides.")
            raise SignalControllerUnavailable(
                "Could not safely initialize manual signal control."
            ) from error
        self._recovered = True

    def _end_active_override(
        self,
        now: float,
        *,
        auto_reverted: bool,
        user_id: Any | None = None,
    ) -> None:
        active = self._active_override
        if active is None:
            return
        connection, cursor = self._require_database()
        ended_at = self._database_timestamp(now)
        try:
            with self._database_lock:
                self._close_emergency_hold(cursor, active["signal_id"], ended_at)
                cursor.execute(
                    "UPDATE signal_logs SET ended_at = %s "
                    "WHERE log_id = %s AND ended_at IS NULL",
                    (ended_at, active["signal_id"]),
                )
                cursor.execute(
                    "UPDATE override_logs SET auto_reverted = %s "
                    "WHERE override_id = %s",
                    (auto_reverted, active["override_id"]),
                )
                if user_id is not None:
                    cursor.execute(
                        "INSERT INTO audit_logs "
                        "(user_id, action, details, logged_at) "
                        "VALUES (%s, %s, %s, %s)",
                        (
                            user_id,
                            "OVERRIDE",
                            "Returned virtual traffic signals to automatic control.",
                            ended_at,
                        ),
                    )
                connection.commit()
        except Exception as error:
            connection.rollback()
            logger.exception("Could not close the active signal override.")
            self._active_override = None
            raise SignalControllerUnavailable(
                "Could not end the active manual signal command."
            ) from error
        self._active_override = None

    def _close_signal_log(self, cursor: Any, ended_at: datetime) -> None:
        if self._active_override is None:
            return
        self._close_emergency_hold(
            cursor,
            self._active_override["signal_id"],
            ended_at,
        )
        cursor.execute(
            "UPDATE signal_logs SET ended_at = %s "
            "WHERE log_id = %s AND ended_at IS NULL",
            (ended_at, self._active_override["signal_id"]),
        )

    @staticmethod
    def _record_emergency_event(
        cursor: Any,
        signal_id: int,
        *,
        event_id: int | None = None,
        alert_id: int | None = None,
    ) -> None:
        """Save an emergency_events row for the EMERGENCY signal log ``signal_id``.

        Manual triggers have no detection, so ``event_id`` stays NULL.
        NOTE: automatic emergency mode is not implemented yet.  When it is,
        call this from the same transaction that inserts the EMERGENCY
        signal_logs row, passing the triggering detection's ``event_id`` (and
        the ``alert_id`` of the sent alert, if any).
        """
        cursor.execute(
            "INSERT INTO emergency_events (event_id, alert_id, signal_id) "
            "VALUES (%s, %s, %s)",
            (event_id, alert_id, signal_id),
        )

    @staticmethod
    def _close_emergency_hold(cursor: Any, signal_id: int, ended_at: datetime) -> None:
        """Record how long the emergency lasted once its signal log ends."""
        cursor.execute(
            "UPDATE emergency_events SET hold_seconds = GREATEST(0, "
            "ROUND(EXTRACT(EPOCH FROM (%s - signal_logs.started_at))))::int "
            "FROM signal_logs "
            "WHERE emergency_events.signal_id = signal_logs.log_id "
            "AND emergency_events.signal_id = %s "
            "AND emergency_events.hold_seconds IS NULL",
            (ended_at, signal_id),
        )

    def _require_database(self) -> tuple[Any, Any]:
        if self._connection is None or self._cursor is None:
            raise SignalControllerUnavailable("Database unavailable.")
        return self._connection, self._cursor

    def _state_at(self, now: float) -> dict[str, Any]:
        active = self._active_override
        if active is None:
            return {
                "mode": "AUTO",
                "action": None,
                "signal_a": None,
                "signal_b": None,
                "expires_at": None,
                "remaining_seconds": None,
                "reason": None,
                "timeout_seconds": None,
            }
        return {
            "mode": active["mode"],
            "action": active["action"],
            "signal_a": active["signal_a"],
            "signal_b": active["signal_b"],
            "expires_at": active["expires_at"],
            "remaining_seconds": max(
                0,
                ceil(active["expires_at"] - now),
            ),
            "reason": active["reason"],
            "timeout_seconds": active["timeout_seconds"],
        }

    @staticmethod
    def _database_timestamp(timestamp: float) -> datetime:
        return datetime.fromtimestamp(timestamp, timezone.utc).replace(tzinfo=None)

    @staticmethod
    def _direction(green_ends: set[str]) -> str:
        if green_ends == {"north", "south"}:
            return "North ↔ South"
        if green_ends == {"north"}:
            return "North → South"
        if green_ends == {"south"}:
            return "South → North"
        return "Both ends Wait"
