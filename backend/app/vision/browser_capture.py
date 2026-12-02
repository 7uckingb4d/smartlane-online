"""In-process detector that turns browser-uploaded frames into inference
results shaped like the standalone vision worker's output.

This lets the backend accept camera frames pushed by a tester's own browser
tab (no local install, no OpenCV device access) while reusing the existing
:class:`~backend.app.logic.decision.DecisionModule` and
:class:`~backend.app.logic.signal_controller.SignalController` unchanged.

Only used when the ``VISION_CAPTURE_MODE`` environment variable is set to
``"browser"``. See :mod:`backend.app.services.browser_vision_adapter` for the
drop-in replacement for :class:`VisionWorkerClient` that reads from this
runner.
"""

from __future__ import annotations

import time
from threading import RLock
from typing import Any

import cv2
import numpy as np

from .detector import YOLODetector, get_detector_config
from .inference import VehicleTracker, vehicle_class_group
from .pipeline import cap_frame, get_global_frame_cap

# A camera with no new frame inside this window is treated as stalled so the
# existing camera-slot UI falls back to its normal FAULT/OFFLINE handling
# instead of showing a vehicle count frozen from several seconds ago.
STALE_AFTER_SECONDS = 5.0


class BrowserCaptureError(RuntimeError):
    """Raised when an uploaded frame cannot be decoded or processed."""


class BrowserCaptureRunner:
    """Resident YOLO detector fed by frames pushed from a browser tab.

    One detector instance is shared by every camera; a separate
    :class:`VehicleTracker` is kept per camera id so that track ids stay
    stable across uploads for the same road end.

    Example:
        runner = BrowserCaptureRunner()
        runner.start()
        result = runner.process_frame(camera_id=3, image_bytes=jpeg_bytes)
    """

    def __init__(self) -> None:
        self.config = get_detector_config()
        self.detector = YOLODetector(
            model_path=self.config["model_path"],
            confidence=self.config["confidence"],
            iou=self.config["iou"],
            image_size=self.config["image_size"],
            device=self.config["device"],
            classes=self.config["classes"],
            reid_model_path=self.config["reid_model_path"],
        )
        self.inference_fps = self.config["inference_fps"]
        self._lock = RLock()
        self._trackers: dict[int, VehicleTracker] = {}
        self._latest: dict[int, dict[str, Any]] = {}
        self._inferences_completed = 0

    def start(self) -> None:
        """Load the YOLO model. Blocking; call once at application startup."""
        self.detector.warmup()

    def stop(self) -> None:
        """Release the model and any cached per-camera state."""
        with self._lock:
            self._trackers.clear()
            self._latest.clear()
        self.detector.unload()

    def process_frame(self, camera_id: int, image_bytes: bytes) -> dict[str, Any]:
        """Run detection + tracking on one uploaded JPEG and cache the result.

        Args:
            camera_id: The database camera id this frame represents (resolved
                from the road end the uploader selected).
            image_bytes: Raw JPEG/PNG bytes captured by the browser.

        Returns:
            The cached inference result for this camera, shaped like one
            entry of the standalone worker's ``camera_results``.

        Raises:
            BrowserCaptureError: The bytes could not be decoded as an image.
        """
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise BrowserCaptureError("Could not decode the uploaded image.")

        max_width, max_height = get_global_frame_cap()
        frame, _ = cap_frame(frame, max_width, max_height)
        timestamp = time.time()

        try:
            raw_detections = self.detector.predict(frame)
            with self._lock:
                tracker = self._trackers.setdefault(
                    camera_id,
                    VehicleTracker(inference_fps=self.inference_fps),
                )
                tracked = tracker.update(raw_detections, timestamp=time.monotonic())
        except Exception as error:  # noqa: BLE001 - surfaced to the uploader/UI
            with self._lock:
                self._inferences_completed += 1
                result = {
                    "camera_id": camera_id,
                    "frame_sequence": self._inferences_completed,
                    "timestamp": timestamp,
                    "status": "error",
                    "detections": [],
                    "inference_fps": self.inference_fps,
                    "actual_inference_fps": 0,
                    "inference_duration_ms": 0,
                    "inferences_completed": self._inferences_completed,
                    "error": str(error),
                }
                self._latest[camera_id] = result
            return result

        detections = [
            {
                "class_id": item["class_id"],
                "class_name": item["class_name"],
                "raw_class_name": item["raw_class_name"],
                "yolo_class_id": item["yolo_class_id"],
                "yolo_class_name": item["yolo_class_name"],
                "yolo_class_confidence": item["yolo_class_confidence"],
                "vehicle_class": item["vehicle_class"],
                "track_id": item["track_id"],
                "confidence": item["confidence"],
                "bbox": item["bbox"],
                "preview_bbox": item["bbox"],
            }
            for item in tracked
            if vehicle_class_group(item["class_name"]) is not None
        ]

        with self._lock:
            self._inferences_completed += 1
            result = {
                "camera_id": camera_id,
                "frame_sequence": self._inferences_completed,
                "timestamp": timestamp,
                "status": "ok",
                "detections": detections,
                "inference_fps": self.inference_fps,
                "actual_inference_fps": self.inference_fps,
                "inference_duration_ms": 0,
                "inferences_completed": self._inferences_completed,
                "error": None,
            }
            self._latest[camera_id] = result
        return result

    def inference_status(self) -> dict[str, Any]:
        """Return a snapshot shaped like the standalone worker's status payload."""
        with self._lock:
            now = time.time()
            camera_results: dict[str, Any] = {}
            active_camera_ids: list[int] = []
            for camera_id, result in list(self._latest.items()):
                stale = (now - (result["timestamp"] or 0)) > STALE_AFTER_SECONDS
                if stale and result["status"] != "error":
                    result = {
                        **result,
                        "status": "error",
                        "detections": [],
                        "error": (
                            "No frame received from the browser in the last "
                            f"{STALE_AFTER_SECONDS:.0f} seconds."
                        ),
                    }
                    self._latest[camera_id] = result
                camera_results[str(camera_id)] = result
                active_camera_ids.append(camera_id)
            return {
                "active_camera_ids": active_camera_ids,
                "camera_results": camera_results,
                "inference_fps": self.inference_fps,
                "actual_inference_fps": self.inference_fps,
                "inferences_completed": self._inferences_completed,
            }

    def latest_detections(self, camera_id: int) -> dict[str, Any] | None:
        with self._lock:
            return self._latest.get(camera_id)

    def reconcile(
        self,
        cameras: list[dict[str, Any]],
        active_camera_ids: list[int],
    ) -> list[dict[str, Any]]:
        """Report camera state derived from recent browser uploads.

        A camera counts as ``running`` only once at least one fresh frame has
        been received; otherwise it stays ``stopped`` so the existing
        camera-slot UI shows OFFLINE/FAULT until the tester's browser tab
        starts pushing frames, exactly as it would for a disconnected real
        camera.
        """
        with self._lock:
            now = time.time()
            statuses = []
            for camera in cameras:
                camera_id = camera["camera_id"]
                result = self._latest.get(camera_id)
                if result is not None and result["status"] == "error" and (
                    now - (result["timestamp"] or 0) <= STALE_AFTER_SECONDS
                ):
                    state = "error"
                elif (
                    result is not None
                    and result["status"] == "ok"
                    and (now - (result["timestamp"] or 0)) <= STALE_AFTER_SECONDS
                ):
                    state = "running"
                else:
                    state = "stopped"
                statuses.append(
                    {
                        "camera_id": camera_id,
                        "source": camera.get("source", ""),
                        "state": state,
                        "error": result.get("error") if result else None,
                        "source_resolution": None,
                        "preview_resolution": None,
                    }
                )
            return statuses
