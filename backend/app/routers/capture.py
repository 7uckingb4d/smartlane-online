"""Browser-pushed camera frame ingestion for zero-install testing.

A tester opens ``/capture`` in any browser (laptop or phone), grants camera
access, and the page periodically POSTs a JPEG snapshot tagged with which
road end (North or South) it represents. This router runs that snapshot
through the resident :class:`BrowserCaptureRunner` so the existing dashboard
and live-control pages see the same shape of data they would get from the
standalone vision worker — no local Python install or camera driver setup
needed on the tester's machine.

Only active when ``VISION_CAPTURE_MODE=browser``; otherwise every route here
reports HTTP 503 so the standalone vision worker path is unaffected.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from ..services.camera_repository import CameraDatabaseUnavailable, CameraRepository
from ..vision.browser_capture import BrowserCaptureError, BrowserCaptureRunner
from .auth import get_current_user
from .vision import get_camera_repository

router = APIRouter()
FRONTEND_PUBLIC_DIR = Path(__file__).resolve().parents[3] / "frontend" / "public"


def get_browser_capture_runner(request: Request) -> BrowserCaptureRunner:
    """Return the process-wide browser capture runner configured at startup."""
    runner = getattr(request.app.state, "browser_capture_runner", None)
    if not isinstance(runner, BrowserCaptureRunner):
        raise HTTPException(
            status_code=503,
            detail=(
                "Browser capture mode is not enabled. Set "
                "VISION_CAPTURE_MODE=browser in .env and restart the backend."
            ),
        )
    return runner


def _camera_id_for_end(repository: CameraRepository, end: str) -> int:
    """Resolve the camera id currently assigned to a North/South road end.

    Reuses the same camera-slot assignment an administrator already makes on
    the Live Control page; browser capture mode does not add a separate
    camera registry.
    """
    try:
        _, slots = repository.read_state()
    except CameraDatabaseUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    normalized = end.strip().casefold()
    if normalized not in ("north", "south"):
        raise HTTPException(
            status_code=422,
            detail="end must be 'north' or 'south'.",
        )

    for slot in slots:
        region = str(slot.get("region") or "").casefold()
        if normalized in region and slot.get("camera_id") is not None:
            return slot["camera_id"]

    raise HTTPException(
        status_code=422,
        detail=(
            f"No camera is assigned to the {end.title()} road end yet. Ask an "
            "Administrator to assign one on the Live Control page first."
        ),
    )


@router.get("/capture", include_in_schema=False)
async def capture_page() -> FileResponse:
    """Serve the zero-install browser camera capture page.

    Example:
        GET /capture -> 200 text/html (capture.html)
    """
    return FileResponse(FRONTEND_PUBLIC_DIR / "capture.html")


@router.post(
    "/api/v1/capture/frame",
    tags=["Capture"],
    summary="Submit one browser-captured camera frame for a road end",
    responses={
        422: {"description": "Unknown road end, no camera assigned, or an undecodable frame"},
        503: {"description": "Browser capture mode is not enabled"},
    },
)
async def submit_capture_frame(
    current_user: Annotated[dict[str, Any], Depends(get_current_user)],
    runner: Annotated[BrowserCaptureRunner, Depends(get_browser_capture_runner)],
    repository: Annotated[CameraRepository, Depends(get_camera_repository)],
    end: str,
    frame: UploadFile = File(...),
) -> dict[str, Any]:
    """Run YOLO detection on one uploaded frame and cache the result.

    ``end`` must be ``"north"`` or ``"south"`` and a camera must already be
    assigned to that road end (any administrator-created camera row works;
    its ``source`` value is not used in this mode). The response mirrors the
    cached per-camera inference result so the capture page can show the
    tester a quick detection count.

    Example:
        curl -X POST "http://host/api/v1/capture/frame?end=north" \
          -H "Authorization: Bearer $TOKEN" \
          -F "frame=@snapshot.jpg"
    """
    camera_id = _camera_id_for_end(repository, end)
    image_bytes = await frame.read()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="The uploaded frame is empty.")

    try:
        result = await asyncio.to_thread(runner.process_frame, camera_id, image_bytes)
    except BrowserCaptureError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "camera_id": camera_id,
        "end": end,
        "status": result["status"],
        "detections": len(result["detections"]),
        "error": result.get("error"),
    }
