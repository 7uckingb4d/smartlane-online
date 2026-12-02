"""HTML route for the live intersection-control interface.

The live-control page uses API routes in this backend to request snapshots,
assignments, and vision updates.  This module itself only serves the page.

Example:
    GET /live
"""

from pathlib import Path

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from ..logic.signal_controller import (
    SignalController,
    SignalControllerUnavailable,
)
from ..schemas.override import ManualOverrideRequest
from ..schemas.signal import SignalControlStateResponse
from .auth import get_current_user

router = APIRouter()
FRONTEND_PUBLIC_DIR = Path(__file__).resolve().parents[3] / "frontend" / "public"


def get_signal_controller(request: Request) -> SignalController:
    """Return the process-wide virtual signal controller."""
    controller = getattr(request.app.state, "signal_controller", None)
    if not isinstance(controller, SignalController):
        raise RuntimeError("SignalController is not configured on the FastAPI app.")
    return controller


def get_signal_operator(
    current_user: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    """Allow manual signal actions to Administrators and Traffic Enforcers."""
    if current_user["role"] not in {"ADMINISTRATOR", "ENFORCER"}:
        raise HTTPException(
            status_code=403,
            detail="Administrator or Traffic Enforcer role required.",
        )
    return current_user


def _control_error(error: SignalControllerUnavailable) -> HTTPException:
    return HTTPException(status_code=503, detail=str(error))


@router.get("/live", include_in_schema=False)
async def live_page() -> FileResponse:
    """Serve the live-control frontend.

    Example:
        GET /live -> 200 text/html (live-control.html)
    """
    return FileResponse(FRONTEND_PUBLIC_DIR / "live-control.html")


@router.get(
    "/api/v1/live-control/state",
    response_model=SignalControlStateResponse,
    tags=["Live Control"],
)
async def get_live_control_state(
    _: Annotated[dict[str, Any], Depends(get_current_user)],
    controller: Annotated[SignalController, Depends(get_signal_controller)],
) -> dict[str, Any]:
    """Return the current mode and expire timed overrides when due."""
    try:
        return controller.get_state()
    except SignalControllerUnavailable as error:
        raise _control_error(error) from error


@router.post(
    "/api/v1/live-control/actions",
    response_model=SignalControlStateResponse,
    tags=["Live Control"],
)
async def apply_live_control_action(
    command: ManualOverrideRequest,
    current_user: Annotated[dict[str, Any], Depends(get_signal_operator)],
    controller: Annotated[SignalController, Depends(get_signal_controller)],
) -> dict[str, Any]:
    """Apply a timed manual signal action."""
    try:
        return controller.apply_action(
            command.action,
            command.timeout_minutes,
            current_user["user_id"],
        )
    except SignalControllerUnavailable as error:
        raise _control_error(error) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post(
    "/api/v1/live-control/automatic",
    response_model=SignalControlStateResponse,
    tags=["Live Control"],
)
async def return_live_control_to_automatic(
    current_user: Annotated[dict[str, Any], Depends(get_signal_operator)],
    controller: Annotated[SignalController, Depends(get_signal_controller)],
) -> dict[str, Any]:
    """End a manual override and resume automatic signal decisions."""
    try:
        return controller.return_to_automatic(current_user["user_id"])
    except SignalControllerUnavailable as error:
        raise _control_error(error) from error