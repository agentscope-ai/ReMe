from ...core import register
from ...schema import FlowError, ManageServiceRequest
from ..base import BaseStep


@register("manage_service_step")
class ManageServiceStep(BaseStep):
    required_job = "manage_service"
    input_model = ManageServiceRequest
    requires_daemon = True

    async def execute(self, ctx):
        caller = ctx.caller
        if caller is None or (caller.custom_route and ctx.request.action == "restart"):
            raise FlowError("forbidden")
        result = await ctx.app.daemon.manage_service(ctx.request, caller=caller)
        if ctx.request.action in {"drain", "resume"}:
            ctx.app.drained = result["drained"]
        return result
