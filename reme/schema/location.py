"""Wire and storage models for location history."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator


class LocationInput(BaseModel):
    """A single location fix captured on a Studio device."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: UUID
    device_id: UUID
    platform: Literal["windows", "macos", "web", "android", "ios"]
    trigger: Literal["interval", "query"]
    captured_at: AwareDatetime
    timezone: str | None = Field(max_length=64)
    latitude: float = Field(strict=True, ge=-90, le=90, allow_inf_nan=False)
    longitude: float = Field(strict=True, ge=-180, le=180, allow_inf_nan=False)
    accuracy_m: float | None = Field(strict=True, ge=0, allow_inf_nan=False)

    @field_validator("captured_at", mode="before")
    @classmethod
    def require_timestamp(cls, value):
        """Accept ISO timestamps or datetimes, without guessing numeric units."""
        if isinstance(value, str):
            return datetime.fromisoformat(value)
        if isinstance(value, datetime):
            return value
        raise ValueError("captured_at must be an ISO 8601 timestamp")

    @field_validator("captured_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Keep persisted and compared times in UTC."""
        return value.astimezone(UTC)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str | None) -> str | None:
        """Keep a device time zone, or an explicit unknown value."""
        if value is not None:
            try:
                ZoneInfo(value)
            except (ZoneInfoNotFoundError, ValueError) as error:
                raise ValueError("Invalid IANA time zone") from error
        return value


class LocationRecord(LocationInput):
    """An acknowledged, durable location fix."""

    received_at: AwareDatetime
    seq: int = Field(gt=0)


class LocationQuery(BaseModel):
    """Page location records in one workspace."""

    model_config = ConfigDict(extra="forbid")

    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=5, ge=1, le=100)
    device_id: UUID | None = None
    snapshot: str | None = Field(default=None, min_length=1, max_length=240)
