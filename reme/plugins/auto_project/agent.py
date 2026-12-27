"""Bind source working directories to projects in the current workspace."""

from reme.app import FlowError, register
from reme.plugins.context_agent.base import ContextAgent
from reme.plugins.file_system import CallScope
from reme.schema.context import ProjectSettings, working_directory_path
from reme.schema.file_path import RemePath, validate_portable_filename


@register("project")
class ProjectContextAgent(ContextAgent):
    """Own the workspace project bindings and resolve project-specific tasks."""

    control_model = ProjectSettings

    def task_path(self, project_name: str | None = None) -> RemePath:
        if project_name is None:
            raise FlowError("invalid_request", "Use manage_project with project_name for project tasks")
        return self.inbox.root.child(project_name).child("TASK.md")

    def _project_dir(self, name: str) -> RemePath:
        return self.config.workspace_path("project_dir").child(name)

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
        async with self.app.component_guard(self.component_type, self.name):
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
