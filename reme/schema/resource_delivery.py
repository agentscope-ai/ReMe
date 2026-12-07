"""Validated delivery state used to protect temporary resource packages."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictStr, field_validator, model_validator

from .event import Event
from .proactive_agent import validate_runtime_names


class ResourceDeliveryReceipt(BaseModel):
    """Read the collector's required delivery fields without interpreting its payload."""

    model_config = ConfigDict(extra="allow")

    runtime_names: list[StrictStr]
    delivered_to: list[StrictStr]
    rejected: dict[StrictStr, JsonValue] = Field(default_factory=dict)
    destination: StrictStr | None = None
    uploaded_path: StrictStr | None = None

    @field_validator("uploaded_path")
    @classmethod
    def validate_uploaded_path(cls, value):
        """A persisted upload acknowledgement must contain a usable remote-relative path."""
        if value is not None:
            Event.validate_paths([value])
        return value

    @model_validator(mode="after")
    def validate_recipients(self):
        """Malformed or conflicting acknowledgements cannot authorize deletion."""
        targets = set(validate_runtime_names(self.runtime_names, allow_empty=True))
        delivered = set(validate_runtime_names(self.delivered_to, allow_empty=True))
        if not delivered.union(self.rejected).issubset(targets) or delivered.intersection(self.rejected):
            raise ValueError("delivery acknowledgements must identify distinct configured recipients")
        return self

    @property
    def pending(self) -> bool:
        """Publication is complete only after upload and all recipient handoffs."""
        return bool(
            set(self.runtime_names) - set(self.delivered_to) - self.rejected.keys()
            or self.destination
            and not self.uploaded_path,
        )


class ResourceUploadHandoff(BaseModel):
    """Pin an uploaded package until its frozen events are admitted or rejected."""

    model_config = ConfigDict(extra="forbid")

    resource_dir: StrictStr
    pending: dict[Annotated[StrictStr, Field(min_length=1, max_length=128)], list[StrictStr]]

    @field_validator("resource_dir")
    @classmethod
    def validate_root(cls, value):
        """Keep frozen receiver roots workspace-relative through retries."""
        Event.validate_paths([value])
        return value

    @field_validator("pending")
    @classmethod
    def validate_targets(cls, value):
        """Keep target validation identical to event admission."""
        for names in value.values():
            validate_runtime_names(names, allow_empty=True)
        return value
