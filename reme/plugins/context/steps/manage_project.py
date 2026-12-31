"""Bind project directories and edit project-specific task templates."""

from typing import Annotated

from pydantic import Field

from reme_app import FlowError, Ref, register
from reme_app.schema import Actions
from reme.core.tools import current_run
from reme.core import BaseStep
from reme.plugins.file_system import CallScope

from ..components.agent.project import ProjectContextAgent
from .manage_agent import AgentScope, Name, Task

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
class ManageProjectStep(BaseStep):
    input_model = ManageProjectRequest
    settings_model = AgentScope
    agent = Ref(ProjectContextAgent)

    async def execute(self, ctx):
        agent = self.agent
        if self.settings.agent_names is not None and agent.name not in self.settings.agent_names:
            raise FlowError("forbidden", "Project agent is unavailable")
        request = ctx.request
        allowed_paths = self.allowed_paths(ctx)
        if request.action == "list":
            root = agent.workspace_dirs.workspace_path("project_dir")
            allowed = await agent.file_system.resolve_allowed_paths(allowed_paths)
            scope = CallScope([root]).restrict(allowed)
            return [
                {"project_name": name, "path": path}
                for name, paths in agent.projects.items()
                if (request.project_name is None or name == request.project_name) and scope.allows(root.child(name))
                for path in paths
            ]
        if allowed_paths is not None or current_run(ctx):
            raise FlowError("forbidden", "Changing a project requires its full workspace")
        return await agent.configure_project(**request.model_dump())
