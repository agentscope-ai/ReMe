"""Bind source working directories to projects in the current workspace."""

from collections.abc import Iterable
from pathlib import PurePath

from pydantic import TypeAdapter

from ...core.registry import R
from ...schema.context import working_directory_path
from ...schema.file_path import RemePath, portable_filename_key, validate_portable_filename
from ..file_system import CallScope
from .base import ContextAgent

_PROJECTS = TypeAdapter(dict[str, list[str]])


@R.register("project")
class ProjectContextAgent(ContextAgent):
    """Own the workspace project bindings and resolve project-specific tasks."""

    async def _start(self):
        await super()._start()
        self._roots = self._parse_roots(self.inbox.control.settings)
        self.projects_version = object()

    def task_path(self, project_name: str | None = None) -> RemePath:
        if project_name is None:
            raise ValueError("Use project_name for project tasks")
        return self.inbox.root.child(project_name).child("TASK.md")

    @staticmethod
    def _parse_roots(settings) -> dict[PurePath, str]:
        roots = {}
        names = {"agent.json", "inbox.json", "inbox", "task.md"}
        for name, paths in _PROJECTS.validate_python(settings.get("projects", {}), strict=True).items():
            validate_portable_filename(name)
            key = portable_filename_key(name)
            if key in names:
                raise ValueError(f"Reserved or conflicting project name: {name!r}")
            names.add(key)
            # Empty stored bindings reserve the spelling of retained notes or tasks.
            for path in paths:
                root = working_directory_path(path)
                if root is None:
                    raise ValueError(f"Expected an absolute working directory: {path!r}")
                owner = roots.setdefault(root, name)
                if owner != name:
                    raise ValueError(f"Project root {path!r} already belongs to {owner!r}")
        return roots

    def _project_dir(self, name: str) -> RemePath:
        return RemePath.from_relative(self.config.project_dir).child(name)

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
        async with self.app_context.component_guard(self.component_type, self.name):
            if not self.is_current():
                raise PermissionError("Project agent was replaced")
            if action in {"bind", "replace", "unbind"}:
                return await self._change_bindings(action, project_name, **options)
            if project_name not in self._roots.values():
                raise ValueError(f"Unknown project: {project_name}")
            task = await self.manage_task(action, project_name=project_name, **options)
            return {"project_name": project_name, **task}

    async def _change_bindings(self, action: str, project_name: str, *, paths: list[str]):
        """Validate the proposed mapping, then publish only after a versioned write succeeds."""
        if not paths:
            raise ValueError("Expected at least one working directory")
        retain = False
        if action == "bind" and project_name not in self._roots.values():
            validate_portable_filename(project_name)
            await self._check_project_dirs(project_name)
        elif action == "unbind" and project_name in self._roots.values():
            retain = await self._has_project_data(project_name)

        def change(settings):
            projects = settings.setdefault("projects", {})
            if action == "bind":
                projects.setdefault(project_name, []).extend(paths)
            elif action == "replace":
                if not projects.get(project_name):
                    raise ValueError(f"Unknown project: {project_name}")
                projects[project_name] = paths
            roots = self._parse_roots(settings)
            if action == "unbind":
                remove = set()
                for path in paths:
                    root = working_directory_path(path)
                    if roots.get(root) != project_name:
                        raise ValueError(f"Directory is not bound to {project_name!r}: {path!r}")
                    remove.add(root)
                roots = {root: name for root, name in roots.items() if root not in remove}
            bound = [str(root) for root, owner in roots.items() if owner == project_name]
            if bound or retain:
                projects[project_name] = bound
            else:
                del projects[project_name]
            return roots

        control = self.inbox.control
        async with control.lock:
            roots = await control.update_locked(change)
            # Only membership changes invalidate the index. Keep the requested path order too.
            if roots != self._roots:
                self.projects_version = object()
            self._roots = roots
        return {"project_name": project_name, "paths": self.projects.get(project_name, [])}

    def target(self, items):
        projects = {self.match_project(item["working_directory"]) for item in items}
        if len(projects) != 1 or None in projects:
            raise ValueError("Project binding changed")
        project = projects.pop()
        root = self._project_dir(project)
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
        path = working_directory_path(working_directory)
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
