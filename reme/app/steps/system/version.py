from ...._version import __version__
from ...core.registry import register
from .. import BaseStep


@register("version_step")
class VersionStep(BaseStep):
    async def execute(self, ctx):
        ctx.metadata.update(app_name=ctx.app.app_name, framework_version=__version__)
        return ctx.app.version
