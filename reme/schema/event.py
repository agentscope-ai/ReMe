"""Immutable observations referencing workspace resources."""

from pathlib import PurePosixPath, PureWindowsPath
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, field_validator


class Event(BaseModel):
    """A small observation referencing workspace files, rather than embedding their contents."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, revalidate_instances="always")

    id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)
    event_ts: AwareDatetime
    source: str = Field(min_length=1)
    description: str
    paths: list[str] = Field(default_factory=list)
    completed_turn_ids: list[str] = Field(default_factory=list, description="Stable identities of completed QA turns.")
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("completed_turn_ids")
    @classmethod
    def validate_turn_ids(cls, values):
        """Count a completed conversation turn once, independently of tools and packages."""
        if any(not value.strip() or len(value) > 256 for value in values):
            raise ValueError("completed turn identities must be nonblank and at most 256 characters")
        return list(dict.fromkeys(values))

    @field_validator("paths")
    @classmethod
    def validate_paths(cls, values: list[str]) -> list[str]:
        """Keep resource references workspace-relative and portable."""
        for value in values:
            path = PurePosixPath(value)
            if any(
                (
                    not value,
                    value.startswith("~"),
                    "\\" in value,
                    PureWindowsPath(value).anchor,
                    path.is_absolute(),
                    ".." in path.parts,
                    path.as_posix() != value,
                    value == ".",
                ),
            ):
                raise ValueError("paths must contain normalized workspace-relative file paths")
        return values
