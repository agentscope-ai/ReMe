"""Expose persistent project routing through the standard Job path."""

from ..base import BaseAgentStep
from ....core.registry import R
from ....schema.auto_project import ManageProjectsRequest


@R.register("manage_projects_step")
class ManageProjectsStep(BaseAgentStep):
    """Keep request validation and permissions at the tool boundary."""

    async def execute(self):
        request = ManageProjectsRequest.model_validate(self.parameters())
        self.require_paths(self.workspace_path)
        self.context.response.answer = await self.agent_manager.manage_projects(request)
        return self.context.response
