from ...core import register
from ...schema import ManageTaskRequest
from ..base import BaseStep


@register("manage_task_step")
class ManageTaskStep(BaseStep):
    required_job = "manage_task"
    input_model = ManageTaskRequest
    requires_daemon = True

    async def execute(self, ctx):
        return await ctx.app.daemon.manage_task(ctx.request, caller=ctx.caller)
