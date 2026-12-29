"""Workspace and permission helpers shared by ReMe business steps."""

from functools import cached_property

from reme_app import BaseStep as FrameworkStep
from reme_app import JobContext, Settings
from reme_app.utils import PromptHandler

from ..schema import PathRestrictions, RemeUri


class StepSettings(Settings):
    allowed_paths: list[RemeUri] | None = None


class BaseStep(FrameworkStep):
    ctx: JobContext
    settings_model = StepSettings

    @cached_property
    def prompt(self):
        return PromptHandler.for_class(type(self), self.ctx.app.config.language)

    @property
    def allowed_paths(self):
        from ..tools import tool_limits

        return PathRestrictions.combine(
            self.ctx.config.allowed_paths, self.settings.allowed_paths, tool_limits.get().get("_allowed_paths")
        )
