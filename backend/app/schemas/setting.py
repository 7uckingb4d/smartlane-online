"""System-setting API schemas."""

from pydantic import BaseModel, Field


class PairingRule(BaseModel):
    """One vehicle-class pair and whether it may pass the narrow road together."""

    rule_id: int
    pair: str = Field(description="Display label such as '2W + 4W'.")
    allowed: bool


class PairingRuleUpdate(BaseModel):
    rule_id: int
    allowed: bool


class SettingsResponse(BaseModel):
    """Signal timing (seconds) and pairing rules."""

    red_clearance_s: int
    min_green_s: int
    max_green_s: int
    emergency_hold_s: int
    pairing: list[PairingRule]


class SettingsUpdate(BaseModel):
    red_clearance_s: int = Field(ge=0)
    min_green_s: int = Field(ge=0)
    max_green_s: int = Field(ge=0)
    emergency_hold_s: int = Field(ge=0)
    pairing: list[PairingRuleUpdate]
