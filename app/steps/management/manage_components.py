from ...core.access.policy import current_caller
from ...core.registry import register
from ...schema import ManageComponentsRequest
from .. import BaseStep


@register("manage_components_step")
class ManageComponentsStep(BaseStep):
    required_job = "manage_components"
    input_model = ManageComponentsRequest

    async def execute(self, ctx):
        return await ctx.app.graph.inspect(ctx.request, caller=current_caller.get())
