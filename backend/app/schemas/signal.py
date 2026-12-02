"""Response contracts for virtual signal control."""

from typing import Literal

from pydantic import BaseModel

from .override import OverrideAction


class SignalControlStateResponse(BaseModel):
    """Current manual-override state, or Automatic when no override is active."""

    mode: Literal["AUTO", "MANUAL", "EMERGENCY"]
    action: OverrideAction | None
    signal_a: Literal["RED", "GREEN"] | None
    signal_b: Literal["RED", "GREEN"] | None
    expires_at: float | None
    remaining_seconds: int | None
    reason: str | None = None
    timeout_seconds: int | None = None
