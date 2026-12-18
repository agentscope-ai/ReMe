"""Only configuration can change project bindings."""

from ...components.context_agent import ProjectContextAgent
from ...components.file_system import CallScope
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.file_path import RemePath
from ..file_system._base import FileSystemStep


@R.register("list_projects_step")
class ListProjectsStep(FileSystemStep):
    context_agent = Ref(ProjectContextAgent, ComponentEnum.CONTEXT_AGENT)

    def configured_scope(self, options):
        self.root = RemePath.from_relative(self.config_value("project_dir"))
        return CallScope((self.root,))

    async def execute(self):
        selected = self.context.get("project_name")
        scope = await self.request_scope()
        self.context.response.answer = [
            {"project_name": name, "path": path}
            for name, paths in self.context_agent.projects.items()
            if (not selected or name == selected) and scope.allows(self.root.child(name))
            for path in paths
        ]
        return self.context.response
