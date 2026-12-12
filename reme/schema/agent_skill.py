"""Workspace file references carried in the ReMe skills prompt."""

from pathlib import PurePosixPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from .file_path import workspace_relative

SkillName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")]


class SkillSpec(BaseModel):
    """One ReMe skill advertised to the model by workspace-relative path."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: SkillName
    description: str = Field(min_length=1)
    path: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        """Require a portable relative path to the skill's Markdown entry point."""
        workspace_relative(value)
        if PurePosixPath(value).name != "SKILL.md" or any(ord(char) < 32 for char in value):
            raise ValueError("skill path must be a workspace-relative path to SKILL.md")
        return value


SKILL_LIST = TypeAdapter(list[SkillSpec])
