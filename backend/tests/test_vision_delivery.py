from threading import RLock
from time import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers.auth import get_current_user
from app.logic.decision import DecisionModule
from app.logic.signal_controller import SignalController
from app.routers.live_control import get_signal_controller
from app.routers.vision import (
    get_vision_worker_client,
    router as vision_router,
)
from app.services.vision_worker_client import VisionWorkerResponseError


class FakeVisionWorkerClient:
    def __init__(self, status=None, error=None):
        self.status = status
        self.error = error
        self.requested_status = False

    async def get_inference_status(self):
        self.requested_status = True
        if self.error is not None:
            raise self.error
        return self.status


def decision_module():
    module = DecisionModule(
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
    module.update_camera_slots(
        [
            {"slot_id": 1, "region": "North End", "camera_id": 7},
            {"slot_id": 2, "region": "South End", "camera_id": 8},
        ]
    )
    return module


def test_authenticated_backend_route_proxies_all_camera_inference_results():
    timestamp = time()
    status = {
        "active_camera_ids": [7],
        "inference_fps": 10.0,
        "camera_results": {
            "7": {
                "camera_id": 7,
                "frame_sequence": 19,
                "timestamp": timestamp,
                "status": "ok",
                "inference_fps": 10.0,
                "detections": [
                    {
                        "class_id": 7,
                        "class_name": "car",
                        "raw_class_name": "truck",
                        "yolo_class_id": 7,
                        "yolo_class_name": "car",
                        "yolo_class_confidence": 0.9,
                        "vehicle_class": "4W",
                        "track_id": 3,
                        "passage_id": None,
                        "confidence": 0.9,
                        "bbox": {"x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 40.0},
                        "preview_bbox": {
                            "x1": 0.1,
                            "y1": 0.2,
                            "x2": 0.3,
                            "y2": 0.4,
                        },
                    }
                ],
                "error": None,
            },
            "8": {
                "camera_id": 8,
                "frame_sequence": 20,
                "timestamp": timestamp,
                "status": "ok",
                "inference_fps": 10.0,
                "detections": [],
                "error": None,
            },
        },
    }
    worker_client = FakeVisionWorkerClient(status)
    app = FastAPI()
    app.include_router(vision_router)
    app.state.decision_module = decision_module()
    app.dependency_overrides[get_signal_controller] = lambda: SignalController(
        None, None, RLock()
    )
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "test-user",
        "role": "USER",
    }
    app.dependency_overrides[get_vision_worker_client] = lambda: worker_client

    response = TestClient(app).get(
        "/api/v1/vision/inference/status",
    )

    assert response.status_code == 200
    assert worker_client.requested_status
    assert "detector" not in response.json()
    assert response.json()["inference_fps"] == 10.0
    assert response.json()["actual_inference_fps"] == 0
    assert response.json()["decision_feed_available"] is True
    assert response.json()["decision_feed_error"] is None
    assert len(response.json()["live_detections"]) == 1
    assert response.json()["live_detections"][0]["camera_id"] == 7
    assert response.json()["live_detections"][0]["class_code"] == "4W"
    assert response.json()["live_detections"][0]["decision"] == "Go"
    assert response.json()["traffic_control"]["automatic_available"] is True
    assert response.json()["traffic_control"]["direction"] == "North → South"
    assert response.json()["traffic_control"]["signals"][0]["decision"] == "Go"
    assert response.json()["camera_results"]["7"]["actual_inference_fps"] == 0
    detection = response.json()["camera_results"]["7"]["detections"][0]
    assert detection["vehicle_class"] == "4W"
    assert detection["class_name"] == "car"
    assert detection["raw_class_name"] == "truck"
    assert detection["track_id"] == 3
    assert detection["preview_bbox"] == {
        "x1": 0.1,
        "y1": 0.2,
        "x2": 0.3,
        "y2": 0.4,
    }


def test_backend_route_returns_worker_error_detail():
    worker_client = FakeVisionWorkerClient(
        error=VisionWorkerResponseError(401, "Worker control authentication required.")
    )
    app = FastAPI()
    app.include_router(vision_router)
    app.state.decision_module = decision_module()
    app.dependency_overrides[get_signal_controller] = lambda: SignalController(
        None, None, RLock()
    )
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "test-user",
        "role": "USER",
    }
    app.dependency_overrides[get_vision_worker_client] = lambda: worker_client

    response = TestClient(app).get("/api/v1/vision/inference/status")

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "The vision worker returned HTTP 401: Worker control authentication required."
    )


def test_backend_route_preserves_inference_status_when_decision_cache_is_unavailable():
    worker_status = {
        "active_camera_ids": [7],
        "camera_results": {},
        "inference_fps": 10.0,
    }
    worker_client = FakeVisionWorkerClient(worker_status)
    app = FastAPI()
    app.include_router(vision_router)
    app.state.decision_module = DecisionModule.unavailable()
    app.dependency_overrides[get_signal_controller] = lambda: SignalController(
        None, None, RLock()
    )
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "test-user",
        "role": "USER",
    }
    app.dependency_overrides[get_vision_worker_client] = lambda: worker_client

    response = TestClient(app).get("/api/v1/vision/inference/status")

    assert response.status_code == 200
    assert response.json()["active_camera_ids"] == [7]
    assert response.json()["decision_feed_available"] is False
    assert response.json()["live_detections"] == []
    assert response.json()["traffic_control"]["automatic_available"] is False
    assert response.json()["traffic_control"]["signals"][0]["decision"] == "Wait"
