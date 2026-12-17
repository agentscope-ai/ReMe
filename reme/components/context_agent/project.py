"""Match source working directories against the configured project roots."""

import ntpath
import posixpath
from collections.abc import Iterable
from pathlib import PurePath, PurePosixPath, PureWindowsPath

from pydantic import TypeAdapter

from .base import ContextAgent
from ...core.registry import R
from ...schema.file_path import RemePath
from ...schema.file_system_error import FileSystemError

_PROJECTS = TypeAdapter(dict[str, list[str]])


def absolute_path(value: str | None) -> PurePath | None:
    """Normalize in the source OS's syntax without consulting the service host."""
    if not isinstance(value, str) or not value or "\0" in value:
        return None
    if PureWindowsPath(value).is_absolute():
        return PureWindowsPath(ntpath.normpath(value))
    if value.startswith("/"):
        return PurePosixPath(posixpath.normpath(value))
    return None


@R.register("project")
class ProjectContextAgent(ContextAgent):
    """Resolve per-turn and per-session project membership from one configuration."""

    kind = "project"

    def __init__(self, *, projects: dict[str, list[str]], **kwargs):
        super().__init__(**kwargs)
        self._roots: dict[PurePath, str] = {}
        for name, paths in _PROJECTS.validate_python(projects, strict=True).items():
            try:
                RemePath((name,))
            except FileSystemError as exc:
                raise ValueError(f"Invalid project name: {name!r}") from exc
            if not name.strip():
                raise ValueError("Project name cannot be blank")
            for path in paths:
                root = absolute_path(path)
                if root is None:
                    raise ValueError(f"Expected an absolute working directory for project {name!r}: {path!r}")
                owner = self._roots.setdefault(root, name)
                if owner != name:
                    raise ValueError(f"Project root {path!r} belongs to both {owner!r} and {name!r}")

    def target(self, items):
        projects = {self.match_project(item["working_directory"]) for item in items}
        if len(projects) != 1 or None in projects:
            raise ValueError("Project binding changed")
        project = projects.pop()
        root = RemePath.from_relative(self.config.project_dir).child(project)
        return root.child("OVERVIEW.md"), {"project_name": project}

    @property
    def projects(self) -> dict[str, list[str]]:
        """Return the effective bindings without exposing mutable lookup state."""
        bindings: dict[str, list[str]] = {}
        for root, name in self._roots.items():
            bindings.setdefault(name, []).append(str(root))
        return bindings

    def match_project(self, working_directory: str | None) -> str | None:
        """Choose the deepest configured ancestor, including the directory itself."""
        path = absolute_path(working_directory)
        if path is None:
            return None
        for root in (path, *path.parents):
            if root in self._roots:
                return self._roots[root]
        return None

    def project_names(self, working_directories: Iterable[str | None]) -> list[str]:
        """Keep each matching project once in order of first occurrence."""
        matches = (self.match_project(path) for path in working_directories)
        return list(dict.fromkeys(name for name in matches if name is not None))
