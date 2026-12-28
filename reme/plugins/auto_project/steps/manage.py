"""Bind project directories and edit project-specific task templates."""

from typing import Annotated

from pydantic import Field

from reme.app import FlowError, Ref, register
from reme.app.schema import Actions
from reme.core.job_scope import current_run
from reme.plugins.context_agent.steps.manage import AgentScope, Name, Task
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.steps.base import ScopedStep

from ..components.agent import ProjectContextAgent

ProjectName = Annotated[
    Name,
    Field(
        description="Project name in the ReMe workspace.",
        json_schema_extra={"description_zh": "ReMe 工作区中的项目名称。"},
    ),
]
_PROJECT = {"project_name": ProjectName}
_PATHS = {
    **_PROJECT,
    "paths": Annotated[
        list[Name],
        Field(
            min_length=1,
            description="Absolute working directories to bind.",
            json_schema_extra={"description_zh": "要绑定的绝对工作目录。"},
        ),
    ],
}
ManageProjectRequest = Actions(
    "Project",
    list={"project_name": (ProjectName | None, None)},
    bind=_PATHS,
    replace=_PATHS,
    unbind=_PATHS,
    get_task=_PROJECT,
    reset_task=_PROJECT,
    update_task={**_PROJECT, "task": Task},
)


@register("manage_project_step")
class ManageProjectStep(ScopedStep):
    input_model = ManageProjectRequest
    settings_model = AgentScope
    agent = Ref(ProjectContextAgent)

    async def execute(self, ctx):
        self.ctx = ctx
        agent = self.agent
        if self.settings.agent_names is not None and agent.name not in self.settings.agent_names:
            raise FlowError("forbidden", "Project agent is unavailable")
        request = ctx.request
        if request.action == "list":
            root = agent.workspace_dirs.workspace_path("project_dir")
            allowed = await agent.file_system.resolve_allowed_paths(self.allowed_paths)
            scope = self.request_grant(agent.file_system, CallScope([root]).restrict(allowed))
            return [
                {"project_name": name, "path": path}
                for name, paths in agent.projects.items()
                if (request.project_name is None or name == request.project_name) and scope.allows(root.child(name))
                for path in paths
            ]
        if self.allowed_paths is not None or current_run(ctx):
            raise FlowError("forbidden", "Changing a project requires its full workspace")
        return await agent.configure_project(**request.model_dump())
