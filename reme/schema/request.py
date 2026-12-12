"""Request schema for service endpoints."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Request(BaseModel):
    """Incoming service request; extra fields are allowed for endpoint-specific payloads."""

    model_config = ConfigDict(extra="allow")

    metadata: dict | None = Field(default=None, description="Request metadata for context")

    @model_validator(mode="before")
    @classmethod
    def public_arguments(cls, data):
        if isinstance(data, dict) and any(
            key.startswith("_") or key in {"stop_event", "stream_queue", "response"} for key in data
        ):
            raise ValueError("Private runtime arguments are unavailable over a service")
        return data
