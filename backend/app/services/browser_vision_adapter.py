"""Adapter that makes :class:`BrowserCaptureRunner` a drop-in replacement for
:class:`~backend.app.services.vision_worker_client.VisionWorkerClient`.

Every route in :mod:`backend.app.routers.vision` talks to "the vision worker"
only through ``VisionWorkerClient``'s small method surface
(``request_json``, ``get_inference_status``, ...). By implementing that same
surface here, backed by browser-pushed frames instead of an HTTP call to a
loopback worker process, those routes (camera-slot status, inference status,
live-control) work unchanged in browser-capture mode.
"""

from __future__ import annotations

from typing import Any

from .vision_worker_client import VisionWorkerError, VisionWorkerResponseError


class BrowserVisionAdapter:
    """Routes the vision-worker HTTP contract to an in-process capture runner."""

    def __init__(self, runner: Any) -> None:
        self._runner = runner

    async def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        normalized = path.strip("/")

        if method == "PUT" and normalized == "api/v1/cameras/reconcile":
            payload = payload or {}
            return self._runner.reconcile(
                payload.get("cameras", []),
                payload.get("active_camera_ids", []),
            )

        if method == "GET" and normalized == "api/v1/inference/status":
            return self._runner.inference_status()

        if method == "GET" and normalized.startswith("api/v1/detection-events/pending"):
            # Browser-captured frames are processed synchronously; there is no
            # separate queue of worker-side events awaiting the backend.
            return {"events": []}

        if method == "POST" and normalized == "api/v1/detection-events/ack":
            events = (payload or {}).get("events", [])
            return {"acknowledged": len(events)}

        if (
            method == "GET"
            and normalized.startswith("api/v1/cameras/")
            and normalized.endswith("/detections/latest")
        ):
            camera_id = int(normalized.split("/")[3])
            result = self._runner.latest_detections(camera_id)
            if result is None:
                raise VisionWorkerResponseError(
                    404, "Inference is not running for this camera."
                )
            return result

        raise VisionWorkerError(
            f"Unsupported request in browser capture mode: {method} {path}"
        )

    async def get_inference_status(self) -> dict[str, Any]:
        return self._runner.inference_status()

    async def get_latest_detections(self, camera_id: int) -> dict[str, Any]:
        return await self.request_json(
            "GET", f"/api/v1/cameras/{camera_id}/detections/latest"
        )

    async def get_pending_detection_events(self, limit: int = 100) -> dict[str, Any]:
        return {"events": []}

    async def acknowledge_detection_events(
        self,
        events: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {"acknowledged": len(events)}
