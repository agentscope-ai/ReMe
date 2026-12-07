"""Validated collection and delivery references for temporary resource packages."""

from pathlib import PurePosixPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictStr, field_validator, model_validator

from .event import Event
from .proactive_agent import validate_runtime_names


def collection_resource_paths(checkpoint) -> list[str]:
    """Read only collection references; parser cursors and other payloads remain opaque."""
    if not isinstance(checkpoint, dict) or not {"resource", "trace", "dialogue"}.intersection(checkpoint):
        raise ValueError("pending.json must identify a resource collection checkpoint")
    references = [checkpoint[key] for key in ("trace", "dialogue") if key in checkpoint]
    # Older tool-only batches can legitimately have no resource.
    if "resource" in checkpoint and (checkpoint["resource"] is not None or "stage" in checkpoint):
        references.append(checkpoint)
    paths = []
    for reference in references:
        resource = reference.get("resource") if isinstance(reference, dict) else None
        if not isinstance(resource, dict) or not isinstance(resource.get("path"), str):
            raise ValueError("pending resource must identify a resource path")
        path = resource["path"]
        paths.extend(Event.validate_paths([path]))
        if "stage" in reference:
            stage = reference["stage"]
            if not isinstance(stage, str) or PurePosixPath(stage).name != stage or not stage.startswith(".harness-"):
                raise ValueError("Invalid pending resource staging directory")
            paths.extend(Event.validate_paths([(PurePosixPath(path).parent / stage).as_posix()]))
    return paths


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
    def pending_count(self) -> int:
        """Count unresolved recipients, or one upload when archiving without recipients."""
        remaining = set(self.runtime_names) - set(self.delivered_to) - self.rejected.keys()
        return len(remaining) or int(bool(self.destination and not self.uploaded_path))

    @property
    def pending(self) -> bool:
        """Publication is complete only after upload and all recipient handoffs."""
        return bool(self.pending_count)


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
