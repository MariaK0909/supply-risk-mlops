
from pydantic import BaseModel, Field, ConfigDict


class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    stock: int = Field(
        ge=0, le=1_000_000
    )

    daily_demand: int = Field(
        gt=0, le=1_000_000
    )

    inbound_qty: int = Field(
        ge=0, le=1_000_000
    )

    lead_time_days: int = Field(
        ge=1, le=365
    )

    safety_stock: int = Field(
        ge=0, le=1_000_000
    )
