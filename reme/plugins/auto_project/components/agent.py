"""Bind source working directories to projects in the current workspace."""

import ntpath
import posixpath
from pathlib import PurePath, PurePosixPath, PureWindowsPath

from pydantic import Field, PrivateAttr, model_validator

from reme.app import FlowError, register
from reme.core.schema.file_path import (
    RemePath,
    portable_filename_key,
    validate_portable_filename,
)
from reme.plugins.context.schema.inbox import AgentSettings
from reme.plugins.context_agent.components.agent.base import ContextAgent
from reme.plugins.file_system import CallScope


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


@register("project")
class ProjectContextAgent(ContextAgent):
    """Own the workspace project bindings and resolve project-specific tasks."""

    control_model = ProjectSettings

    def task_path(self, project_name: str | None = None) -> RemePath:
        if project_name is None:
            raise FlowError("invalid_request", "Use manage_project with project_name for project tasks")
        return self.inbox.root.child(project_name).child("TASK.md")

    def _project_dir(self, name: str) -> RemePath:
        return self.workspace_dirs.workspace_path("project_dir").child(name)

    async def _check_project_dirs(self, name: str):
        targets = (self._project_dir(name), self.inbox.root.child(name))
        async with self.file_system.files(scope=CallScope(targets)) as files:
            for path in targets:
                entry = await files.exists(path)
                if entry and entry.kind != "directory":
                    raise ValueError(f"Project name conflicts with {path}")

    async def _has_project_data(self, name: str) -> bool:
        notes, task = self._project_dir(name), self.task_path(name)
        async with self.file_system.files(scope=CallScope((notes, task))) as files:
            return bool(await files.exists(notes) or await files.exists(task))

    async def configure_project(self, action: str, project_name: str, **options) -> dict:
        """Serialize edits with batch selection so a batch keeps its chosen project."""
        async with self.batch_lock:
            if not self.is_current():
                raise PermissionError("Project agent was replaced")
            if action in {"bind", "replace", "unbind"}:
                return await self._change_bindings(action, project_name, **options)
            if not self.inbox.control.settings.projects.get(project_name):
                raise ValueError(f"Unknown project: {project_name}")
            task = await self.manage_task(action, project_name=project_name, **options)
            return {"project_name": project_name, **task}

    async def _change_bindings(self, action: str, project_name: str, *, paths: list[str]):
        """Validate the proposed mapping, then publish only after a versioned write succeeds."""
        if not paths:
            raise ValueError("Expected at least one working directory")
        validate_portable_filename(project_name)
        if action == "bind":
            await self._check_project_dirs(project_name)
        retain = action == "unbind" and await self._has_project_data(project_name)

        def change(settings):
            projects = settings.projects
            if action == "bind":
                projects.setdefault(project_name, []).extend(paths)
            elif not projects.get(project_name):
                raise ValueError(f"Unknown project: {project_name}")
            elif action == "replace":
                projects[project_name] = paths
            else:
                bound = {working_directory_path(path): path for path in projects[project_name]}
                for root in {working_directory_path(path) for path in paths}:
                    if root not in bound:
                        raise ValueError(f"Directory is not bound to {project_name!r}: {root!r}")
                    del bound[root]
                if bound or retain:
                    projects[project_name] = list(bound.values())
                else:
                    del projects[project_name]

        control = self.inbox.control
        async with control.lock:
            await control.update_locked(change)
        return {"project_name": project_name, "paths": self.projects.get(project_name, [])}

    def memory_dir(self, item):
        name = self.match_project(item["working_directory"])
        return self._project_dir(name) if name else None

    @property
    def projects(self) -> dict[str, list[str]]:
        """Return the effective bindings without exposing mutable lookup state."""
        return {name: paths.copy() for name, paths in self.inbox.control.settings.projects.items() if paths}

    def match_project(self, working_directory: str | None) -> str | None:
        return self.inbox.control.settings.match(working_directory)
