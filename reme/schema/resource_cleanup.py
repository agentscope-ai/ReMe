"""Retention policy for temporary resources, independent of file catalogs."""

from pathlib import PurePosixPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from .event import Event

RetentionDays = Annotated[StrictInt, Field(gt=0)]


class ResourceCleanupPolicy(BaseModel):
    """Apply the most specific directory override beneath ``resource_dir``."""

    model_config = ConfigDict(extra="forbid")

    ttl_days: RetentionDays = 3
    overrides: dict[str, RetentionDays] = Field(default_factory=dict)

    @field_validator("overrides")
    @classmethod
    def validate_directories(cls, value):
        """Require literal normalized directory paths, never traversal or globs."""
        Event.validate_paths(list(value))
        if any(any(char in directory for char in "*?[]") for directory in value):
            raise ValueError("overrides must use literal resource-relative directory paths")
        return value

    def days_for(self, relative: str) -> int:
        """Match directory components rather than string prefixes."""
        path = PurePosixPath(relative)
        matches = [directory for directory in self.overrides if path.is_relative_to(directory)]
        return (
            self.overrides[max(matches, key=lambda name: len(PurePosixPath(name).parts))] if matches else self.ttl_days
        )
