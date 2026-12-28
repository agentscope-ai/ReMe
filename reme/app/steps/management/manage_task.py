from ...components.daemon_client import BaseDaemonClient
from ...core.access.policy import current_caller
from ...core.registry import register
from ...schema import ManageTaskRequest
from .. import BaseStep, Ref


@register("manage_task_step")
class ManageTaskStep(BaseStep):
    required_job = "manage_task"
    input_model = ManageTaskRequest
    daemon_client = Ref(BaseDaemonClient)

    async def execute(self, ctx):
        return await self.daemon_client.manage_task(ctx.request, caller=current_caller.get())
