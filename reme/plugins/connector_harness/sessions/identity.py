"""Validate harness session identities and inclusive line ranges."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator

from reme.core.schema.file_path import (
    RemePath,
    portable_filename_key,
    validate_portable_filename,
)


@dataclass(frozen=True)
class Session:
    harness: str
    session_id: str

    def __post_init__(self):
        RemePath((self.harness, self.session_id))
        validate_portable_filename(self.harness)
        validate_portable_filename(self.session_id)
        if portable_filename_key(self.session_id) == "baseline.json":
            raise ValueError("Reserved session directory name: baseline.json")

    @property
    def key(self):
        return f"{self.harness}/{self.session_id}"

    def folder(self, root):
        return root.child(self.harness).child(self.session_id)

    def path(self, root, name="messages.jsonl"):
        return self.folder(root).child(name)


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
