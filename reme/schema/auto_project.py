"""Source-machine project routing, independent of the server filesystem."""

import ntpath
import posixpath
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .proactive_runtime import AgentName

MemoryScope = Literal["personal", "procedure", "wiki", "project"]


def validate_project_name(value):
    """Share project directory identities with the workspace's project files."""
    from .notebook import normalize_project

    if not isinstance(value, str) or not value.strip():
        raise ValueError("project_name must be a nonblank string")
    return normalize_project(value)


def source_path(value):
    """Normalize absolute source text without resolving paths on this machine."""
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value) or value.startswith("~"):
        raise ValueError("project paths must be absolute paths")
    windows = PureWindowsPath(value)
    if windows.is_absolute():
        return PureWindowsPath(ntpath.normpath(value)).as_posix().lower()
    if not value.startswith("/") or "\\" in value:
        raise ValueError("project paths must be absolute paths")
    return posixpath.normpath(value)


def validate_projects(value):
    """Reject ambiguous roots and normalize each project's complete path list."""
    if not isinstance(value, dict):
        raise ValueError("projects must be an object")
    projects, owners = {}, {}
    for name, paths in value.items():
        name = validate_project_name(name)
        if name in projects or not isinstance(paths, list):
            raise ValueError("projects require distinct names and lists of absolute paths")
        roots = list(dict.fromkeys(source_path(path) for path in paths))
        for root in roots:
            if root in owners:
                raise ValueError(f"Project path {root} already belongs to {owners[root]}")
            owners[root] = name
        projects[name] = roots
    return projects


def match_project(directory, projects):
    """Choose the deepest directory root, respecting path-component boundaries."""
    try:
        directory = source_path(directory)
    except ValueError:
        return None
    path_type = PureWindowsPath if PureWindowsPath(directory).is_absolute() else PurePosixPath
    current = path_type(directory)
    matches = [
        (len(path_type(root).parts), name)
        for name, roots in projects.items()
        for root in roots
        if current.is_relative_to(path_type(root))
    ]
    return max(matches)[1] if matches else None


class MemoryTarget(BaseModel):
    """One trusted, workspace-relative memory destination per model session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: MemoryScope
    project_name: str | None = None

    @model_validator(mode="after")
    def valid_project(self):
        """A project target always carries one canonical directory identity."""
        if (self.scope == "project") != (self.project_name is not None):
            raise ValueError("Only project targets require project_name")
        if self.project_name is not None and validate_project_name(self.project_name) != self.project_name:
            raise ValueError("project_name must be normalized")
        return self

    def directory(self, config):
        """Derive the directory from configured roots instead of model-supplied paths."""
        return (
            f"{config.project_dir}/{self.project_name}"
            if self.scope == "project"
            else f"{config.digest_dir}/{self.scope}"
        )


class ManageAutoProjectsRequest(BaseModel):
    """Strict CRUD for one project Runtime's persisted path mapping."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["list", "upsert", "delete"]
    agent_name: AgentName = "auto_project"
    project_name: str | None = None
    paths: list[str] | None = None
    expected_projects: dict[str, list[str]] | None = Field(default=None, description="Optional optimistic read version")

    _project_name = field_validator("project_name", mode="before")(validate_project_name)

    @model_validator(mode="after")
    def action_fields(self):
        """Reject fields that an operation would silently ignore."""
        supplied = self.model_fields_set - {"action", "agent_name"}
        allowed = {
            "list": set(),
            "upsert": {"project_name", "paths", "expected_projects"},
            "delete": {"project_name", "expected_projects"},
        }[self.action]
        if supplied - allowed:
            raise ValueError(f"Unsupported fields for {self.action}")
        if self.action != "list" and self.project_name is None:
            raise ValueError("project_name is required")
        if self.action == "upsert":
            if self.paths is None:
                raise ValueError("paths is required")
            self.paths = validate_projects({self.project_name: self.paths})[self.project_name]
        if "expected_projects" in supplied:
            self.expected_projects = validate_projects(self.expected_projects)
        return self
