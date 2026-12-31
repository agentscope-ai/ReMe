from ...core import register
from ...schema import ManagePluginsRequest
from ..base import BaseStep


@register("manage_plugins_step")
class ManagePluginsStep(BaseStep):
    required_job = "manage_plugins"
    input_model = ManagePluginsRequest

    async def execute(self, ctx):
        return ctx.app.plugins.inspect(ctx.request)
