from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    demand_level: Literal[1, 2, 3] = Field(
        ..., description="Current market demand level: 1 low, 2 medium, 3 high."
    )
    time_step: int = Field(..., ge=0, description="Zero-based time index within an episode.")
    last_price: float = Field(..., ge=0.0, description="Most recent absolute price charged.")
    task_id: str = Field(..., min_length=1, description="OpenEnv task identifier.")


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    price_level: Literal[0, 1, 2] = Field(
        ..., description="Discrete pricing action: 0 low, 1 medium, 2 high."
    )


class Reward(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reward: float = Field(..., ge=0.0, le=1.0, description="Normalized step reward.")
    revenue: float = Field(..., ge=0.0, description="Raw revenue earned at the step.")
    customers: int = Field(..., ge=0, description="Number of customers converted at the step.")
    penalty: float = Field(..., ge=0.0, description="Penalty applied for poor pricing choices.")
    price: float = Field(..., ge=0.0, description="Absolute price used for the step.")

    @field_validator("reward")
    @classmethod
    def ensure_normalized(cls, value: float) -> float:
        return round(float(value), 6)
