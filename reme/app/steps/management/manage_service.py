from ...components.daemon_client import BaseDaemonClient
from ...core.access.policy import current_caller
from ...core.registry import register
from ...schema import ManageServiceRequest
from .. import BaseStep, Ref


@register("manage_service_step")
class ManageServiceStep(BaseStep):
    required_job = "manage_service"
    input_model = ManageServiceRequest
    daemon_client = Ref(BaseDaemonClient)

    async def execute(self, ctx):
        result = await self.daemon_client.manage_service(ctx.request, caller=current_caller.get())
        if ctx.request.action in {"drain", "resume"}:
            ctx.app.schedules.drained = result["drained"]
        return result
