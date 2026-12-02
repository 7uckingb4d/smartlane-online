from threading import RLock
from time import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.logic.signal_controller import (
    SignalController,
    SignalControllerUnavailable,
)
from app.routers.auth import get_current_user
from app.routers.live_control import (
    get_signal_controller,
    router as live_control_router,
)
from app.routers.vision import (
    get_decision_module,
    get_vision_worker_client,
    router as vision_router,
)


class FakeConnection:
    def __init__(self, *, fail_commit_number=None):
        self.commits = 0
        self.rollbacks = 0
        self.fail_commit_number = fail_commit_number

    def commit(self):
        self.commits += 1
        if self.commits == self.fail_commit_number:
            raise RuntimeError("commit failed")

    def rollback(self):
        self.rollbacks += 1


class FakeCursor:
    def __init__(self):
        self.queries = []
        self._next_log_id = 1
        self._next_override_id = 1
        self._row = None

    def execute(self, query, parameters=None):
        self.queries.append((query, parameters))
        if "RETURNING log_id" in query:
            self._row = {"log_id": self._next_log_id}
            self._next_log_id += 1
        elif "RETURNING override_id" in query:
            self._row = {"override_id": self._next_override_id}
            self._next_override_id += 1
        else:
            self._row = None

    def fetchone(self):
        return self._row


class FakeVisionWorkerClient:
    async def get_inference_status(self):
        timestamp = time()
        return {
            "active_camera_ids": [7, 8],
            "inference_fps": 10.0,
            "camera_results": {
                "7": {
                    "camera_id": 7,
                    "frame_sequence": 1,
                    "timestamp": timestamp,
                    "status": "error",
                    "detections": [],
                    "inference_fps": 10.0,
                    "error": "Camera fault.",
                },
                "8": {
                    "camera_id": 8,
                    "frame_sequence": 1,
                    "timestamp": timestamp,
                    "status": "ok",
                    "detections": [],
                    "inference_fps": 10.0,
                },
            },
        }


def make_controller(*, fail_commit_number=None):
    connection = FakeConnection(fail_commit_number=fail_commit_number)
    cursor = FakeCursor()
    controller = SignalController(connection, cursor, RLock())
    return controller, connection, cursor


@pytest.mark.parametrize(
    ("action", "mode", "signal_a", "signal_b"),
    [
        ("FORCE_A", "MANUAL", "GREEN", "RED"),
        ("FORCE_B", "MANUAL", "RED", "GREEN"),
        ("ALL_RED", "MANUAL", "RED", "RED"),
        ("EMERGENCY_CLEAR", "EMERGENCY", "RED", "RED"),
    ],
)
def test_manual_actions_map_to_timed_signal_states(
    action,
    mode,
    signal_a,
    signal_b,
):
    controller, connection, cursor = make_controller()

    state = controller.apply_action(action, 2, "operator-id", now=1_000)

    assert state == {
        "mode": mode,
        "action": action,
        "signal_a": signal_a,
        "signal_b": signal_b,
        "expires_at": 1_120,
        "remaining_seconds": 120,
        "reason": controller.ACTIONS[action][3],
        "timeout_seconds": 120,
    }
    assert connection.commits == 2
    assert any("INSERT INTO signal_logs" in query for query, _ in cursor.queries)
    assert any("INSERT INTO override_logs" in query for query, _ in cursor.queries)


def test_new_action_replaces_signal_phase_and_resets_timeout():
    controller, _, cursor = make_controller()
    controller.apply_action("FORCE_A", 1, "operator-id", now=1_000)

    state = controller.apply_action("FORCE_B", 3, "operator-id", now=1_030)

    assert state["signal_a"] == "RED"
    assert state["signal_b"] == "GREEN"
    assert state["expires_at"] == 1_210
    close_queries = [
        parameters
        for query, parameters in cursor.queries
        if "UPDATE signal_logs SET ended_at" in query and "WHERE log_id" in query
    ]
    assert len(close_queries) == 1
    assert close_queries[0][1] == 1


def test_signal_log_records_latest_queue_counts():
    connection = FakeConnection()
    cursor = FakeCursor()
    controller = SignalController(
        connection,
        cursor,
        RLock(),
        queue_counts_provider=lambda: (2, 3),
    )

    controller.apply_action("FORCE_A", 1, "operator-id", now=1_000)

    signal_log_parameters = next(
        parameters
        for query, parameters in cursor.queries
        if "INSERT INTO signal_logs" in query
    )
    assert signal_log_parameters[4:6] == (2, 3)


def test_timeout_expiry_returns_to_automatic_and_marks_override_reverted():
    controller, _, cursor = make_controller()
    controller.apply_action("ALL_RED", 1, "operator-id", now=1_000)

    state = controller.get_state(now=1_060)

    assert state["mode"] == "AUTO"
    assert state["action"] is None
    assert any(
        "UPDATE override_logs SET auto_reverted = %s" in query
        and parameters == (True, 1)
        for query, parameters in cursor.queries
    )


def test_emergency_clear_saves_emergency_event_and_records_hold_on_expiry():
    controller, _, cursor = make_controller()
    controller.apply_action("EMERGENCY_CLEAR", 1, "operator-id", now=1_000)

    inserts = [
        parameters
        for query, parameters in cursor.queries
        if "INSERT INTO emergency_events" in query
    ]
    assert inserts == [(None, None, 1)]

    controller.get_state(now=1_060)

    assert any(
        "UPDATE emergency_events SET hold_seconds" in query
        for query, _ in cursor.queries
    )


def test_manual_override_without_emergency_does_not_save_emergency_event():
    controller, _, cursor = make_controller()
    controller.apply_action("FORCE_A", 1, "operator-id", now=1_000)

    assert not any(
        "INSERT INTO emergency_events" in query for query, _ in cursor.queries
    )


def test_explicit_automatic_return_is_audited_without_auto_revert_flag():
    controller, _, cursor = make_controller()
    controller.apply_action("FORCE_A", 2, "operator-id", now=1_000)

    state = controller.return_to_automatic("operator-id", now=1_030)

    assert state["mode"] == "AUTO"
    assert any(
        "UPDATE override_logs SET auto_reverted = %s" in query
        and parameters == (False, 1)
        for query, parameters in cursor.queries
    )
    assert any("INSERT INTO audit_logs" in query for query, _ in cursor.queries)


def test_manual_overlay_takes_precedence_over_camera_fault():
    controller, _, _ = make_controller()
    controller.apply_action("FORCE_B", 1, "operator-id", now=1_000)
    response = {
        "live_detections": [
            {"camera_id": 7, "decision": "Wait"},
            {"camera_id": 8, "decision": "Wait"},
        ],
        "traffic_control": {
            "automatic_available": False,
            "warning": "Automatic signal control is paused: South camera is at fault.",
            "signals": [
                {
                    "end": "north",
                    "camera_id": 7,
                    "light": "red",
                    "decision": "Wait",
                },
                {
                    "end": "south",
                    "camera_id": 8,
                    "light": "red",
                    "decision": "Wait",
                },
            ],
        },
    }

    result = controller.apply_to_inference_response(response, now=1_010)

    assert result["traffic_control"]["automatic_available"] is False
    assert "South camera is at fault" in result["traffic_control"]["warning"]
    assert result["traffic_control"]["mode"] == "MANUAL"
    assert [signal["decision"] for signal in result["traffic_control"]["signals"]] == [
        "Wait",
        "Go",
    ]
    assert [item["decision"] for item in result["live_detections"]] == [
        "Wait",
        "Go",
    ]


def test_inference_route_returns_manual_signals_during_camera_fault():
    from app.logic.decision import DecisionModule

    controller, _, _ = make_controller()
    controller.apply_action("FORCE_B", 2, "operator-id", now=time())
    decision_module = DecisionModule(
        [
            {
                "class_id": 1,
                "class_code": "4W",
                "class_label": "Four-wheeler",
                "priority": 2,
            }
        ],
        [],
    )
    decision_module.update_camera_slots(
        [
            {
                "slot_id": 1,
                "region": "North End",
                "camera_id": 7,
                "status": "FAULT",
            },
            {
                "slot_id": 2,
                "region": "South End",
                "camera_id": 8,
                "status": "ONLINE",
            },
        ]
    )
    app = FastAPI()
    app.include_router(vision_router)
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "operator-id",
        "role": "ENFORCER",
    }
    app.dependency_overrides[get_vision_worker_client] = lambda: (
        FakeVisionWorkerClient()
    )
    app.dependency_overrides[get_decision_module] = lambda: decision_module
    app.dependency_overrides[get_signal_controller] = lambda: controller

    response = TestClient(app).get("/api/v1/vision/inference/status")

    assert response.status_code == 200
    traffic_control = response.json()["traffic_control"]
    assert traffic_control["automatic_available"] is False
    assert traffic_control["mode"] == "MANUAL"
    assert traffic_control["signals"][0]["decision"] == "Wait"
    assert traffic_control["signals"][1]["decision"] == "Go"
    assert "camera 7 is currently at fault" in traffic_control["warning"]


def test_failed_database_commit_does_not_activate_manual_command():
    controller, connection, _ = make_controller(fail_commit_number=2)

    with pytest.raises(SignalControllerUnavailable):
        controller.apply_action("FORCE_A", 1, "operator-id", now=1_000)

    assert connection.rollbacks == 1
    assert controller.get_state(now=1_001)["mode"] == "AUTO"


def test_failed_expiry_log_still_fails_safe_to_automatic():
    controller, connection, _ = make_controller(fail_commit_number=3)
    controller.apply_action("FORCE_A", 1, "operator-id", now=1_000)

    with pytest.raises(SignalControllerUnavailable):
        controller.get_state(now=1_060)

    assert connection.rollbacks == 1
    assert controller.get_state(now=1_061)["mode"] == "AUTO"


def test_backend_restart_closes_stale_manual_signal_logs():
    controller, connection, cursor = make_controller()

    state = controller.get_state(now=1_000)

    assert state["mode"] == "AUTO"
    assert connection.commits == 1
    assert any(
        "UPDATE override_logs SET auto_reverted = TRUE" in query
        for query, _ in cursor.queries
    )
    assert any(
        "UPDATE signal_logs SET ended_at = %s" in query
        and "mode IN ('MANUAL', 'EMERGENCY')" in query
        for query, _ in cursor.queries
    )


@pytest.mark.parametrize("role", ["ADMINISTRATOR", "ENFORCER"])
def test_live_control_routes_enforce_roles_and_apply_actions(role):
    controller, _, _ = make_controller()
    app = FastAPI()
    app.include_router(live_control_router)
    app.dependency_overrides[get_signal_controller] = lambda: controller
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "operator-id",
        "role": role,
    }
    client = TestClient(app)

    state_response = client.get("/api/v1/live-control/state")

    assert state_response.status_code == 200
    assert state_response.json()["mode"] == "AUTO"

    response = client.post(
        "/api/v1/live-control/actions",
        json={"action": "FORCE_A", "timeout_minutes": 1},
    )

    assert response.status_code == 200
    assert response.json()["mode"] == "MANUAL"
    assert response.json()["signal_a"] == "GREEN"

    automatic_response = client.post("/api/v1/live-control/automatic")

    assert automatic_response.status_code == 200
    assert automatic_response.json()["mode"] == "AUTO"


def test_live_control_routes_reject_unauthorized_role():
    controller, _, cursor = make_controller()
    app = FastAPI()
    app.include_router(live_control_router)
    app.dependency_overrides[get_signal_controller] = lambda: controller
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "viewer-id",
        "role": "VIEWER",
    }
    client = TestClient(app)

    response = client.post(
        "/api/v1/live-control/actions",
        json={"action": "FORCE_A", "timeout_minutes": 1},
    )

    assert response.status_code == 403
    assert cursor.queries == []


def test_live_control_routes_validate_timeout_range():
    controller, _, cursor = make_controller()
    app = FastAPI()
    app.include_router(live_control_router)
    app.dependency_overrides[get_signal_controller] = lambda: controller
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "operator-id",
        "role": "ADMINISTRATOR",
    }
    client = TestClient(app)

    response = client.post(
        "/api/v1/live-control/actions",
        json={"action": "FORCE_A", "timeout_minutes": 6},
    )

    assert response.status_code == 422
    assert cursor.queries == []
