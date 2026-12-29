"""Workspace and permission helpers shared by ReMe business steps."""

from reme_app import BaseStep as FrameworkStep
from reme_app import JobContext, Settings

from ..schema import PathRestrictions, RemeUri


class StepSettings(Settings):
    allowed_paths: list[RemeUri] | None = None


class BaseStep(FrameworkStep):
    settings_model = StepSettings

    def allowed_paths(self, ctx: JobContext):
        from ..tools import tool_limits

        return PathRestrictions.combine(
            ctx.config.allowed_paths, self.settings.allowed_paths, tool_limits.get().get("_allowed_paths")
        )
