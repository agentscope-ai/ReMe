"""Validated source identities, line references and context queries."""

import ntpath
import posixpath
from dataclasses import dataclass
from pathlib import PurePath, PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .file_path import RemePath, validate_portable_filename


def working_directory_path(value: str | None) -> PurePath | None:
    """Normalize in the source OS's syntax without consulting the service host."""
    if not isinstance(value, str) or not value or "\0" in value:
        return None
    if PureWindowsPath(value).is_absolute():
        return PureWindowsPath(ntpath.normpath(value))
    if value.startswith("/"):
        return PurePosixPath(posixpath.normpath(value))
    return None


@dataclass(frozen=True)
class Session:
    harness: str
    session_id: str

    def __post_init__(self):
        RemePath((self.harness, self.session_id))
        validate_portable_filename(self.harness)
        validate_portable_filename(self.session_id, suffix=".session.json")

    @property
    def key(self):
        return f"{self.harness}/{self.session_id}"

    def path(self, root, suffix=".jsonl"):
        return root.child(self.harness).child(self.session_id + suffix)


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    harness: str
    session_id: str
    ranges: list[list[int]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_ranges(self):
        if any(len(pair) != 2 or not 1 <= pair[0] <= pair[1] for pair in self.ranges):
            raise ValueError("Expected inclusive, positive line ranges")
        return self


class ContextQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_min_length=1)
    type: Literal["session", "global", "project"] | None = None
    harness: str | None = None
    session_id: str | None = None
    project_name: str | None = None
    group_by: Literal["harness"] | None = None
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=20)

    @model_validator(mode="after")
    def validate_filters(self):
        if self.harness or self.session_id or self.group_by:
            if self.type not in (None, "session"):
                raise ValueError("Expected a session query")
            self.type = "session"
        if self.project_name:
            if self.type == "global":
                raise ValueError("Unexpected project_name")
            self.type = self.type or "session"
        return self
