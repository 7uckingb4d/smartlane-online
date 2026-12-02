"""Request contracts for virtual signal overrides."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


OverrideAction = Literal["FORCE_A", "FORCE_B", "ALL_RED", "EMERGENCY_CLEAR"]


class ManualOverrideRequest(BaseModel):
    """A timed action requested from the Live Control page."""

    model_config = ConfigDict(extra="forbid")

    action: OverrideAction
    timeout_minutes: int = Field(default=2, ge=1, le=5, strict=True)
