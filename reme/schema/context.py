"""Validated source identities, line references and context queries."""

import ntpath
import posixpath
from dataclasses import dataclass
from pathlib import PurePath, PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from .file_path import RemePath, portable_filename_key, validate_portable_filename


class AgentSettings(BaseModel):
    """User-editable fields in an agent's agent.json."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    enabled: bool = True


class ProjectSettings(AgentSettings):
    projects: dict[str, list[str]] = Field(default_factory=dict)
    _roots: dict[PurePath, str] = PrivateAttr()

    @model_validator(mode="after")
    def validate_bindings(self):
        roots = {}
        names = {"agent.json", "inbox.json", "inbox", "task.md"}
        for name, paths in self.projects.items():
            validate_portable_filename(name)
            key = portable_filename_key(name)
            if key in names:
                raise ValueError(f"Reserved or conflicting project name: {name!r}")
            names.add(key)
            # Empty stored bindings reserve the spelling of retained notes or tasks.
            normalized = {}
            for path in paths:
                root = working_directory_path(path)
                if root is None:
                    raise ValueError(f"Expected an absolute working directory: {path!r}")
                owner = roots.setdefault(root, name)
                if owner != name:
                    raise ValueError(f"Project root {path!r} already belongs to {owner!r}")
                normalized[root] = None
            self.projects[name] = [str(root) for root in normalized]
        self._roots = roots
        return self

    def match(self, working_directory: str | None) -> str | None:
        """Choose the deepest configured ancestor, including the directory itself."""
        path = working_directory_path(working_directory)
        if path is None:
            return None
        for root in (path, *path.parents):
            if root in self._roots:
                return self._roots[root]
        return None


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


SUMMARY = "SUMMARY.md"
CONTEXT_TYPES = ("global", "session", "project", "plugin")


def summary_identity(config, path: RemePath) -> tuple[str, dict[str, str]] | None:
    """Only a canonical entry at the configured depth identifies a memory."""
    if path.name != SUMMARY:
        return None
    folder = path.parent
    if folder == config.workspace_path("global_dir"):
        return "global", {}
    if folder.parent == config.workspace_path("project_dir"):
        return "project", {"project_name": folder.name}
    if folder.parent == config.workspace_path("plugin_dir"):
        return "plugin", {"agent_name": folder.name}
    if folder.parent.parent == config.workspace_path("session_dir"):
        return "session", {"harness": folder.parent.name, "session_id": folder.name}
    return None


class ContextQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_min_length=1)
    type: Literal["global", "session", "project", "plugin"] | None = None
    harness: str | None = None
    session_id: str | None = None
    project_name: str | None = None
    agent_name: str | None = None
    group_by: Literal["harness"] | None = None
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=20)

    @model_validator(mode="after")
    def validate_filters(self):
        if self.harness or self.session_id or self.group_by:
            if self.type not in (None, "session"):
                raise ValueError("Expected a session query")
            self.type = "session"
        if self.project_name and self.type != "project":
            raise ValueError("project_name requires type=project")
        if self.agent_name and self.type != "plugin":
            raise ValueError("agent_name requires type=plugin")
        return self
