"""Authenticated reads for persisted, Re-ID-deduplicated vehicle detections."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query

from ..schemas.vision import RecentUniqueDetectionResponse
from ..services.detection_event_repository import DetectionEventRepository
from .auth import get_current_user


router = APIRouter()


@router.get(
    "/api/v1/detection-events/recent",
    response_model=list[RecentUniqueDetectionResponse],
    tags=["Detection Events"],
    summary="List the 10 most recent unique vehicle detections",
)
async def list_recent_unique_detections(
    _: Annotated[dict[str, Any], Depends(get_current_user)],
    limit: Annotated[int, Query(ge=1, le=10)] = 10,
) -> list[dict[str, Any]]:
    """Return one latest event row per linked passage or unmatched track."""
    from .. import main as backend_main

    if backend_main.connection is None or backend_main.cursor is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    repository = DetectionEventRepository(
        backend_main.connection,
        backend_main.cursor,
        backend_main.database_lock,
    )
    return repository.list_recent_unique_events(limit)
