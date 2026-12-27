"""Workspace and permission helpers shared by ReMe business steps."""

from functools import cached_property

from ..app import BaseStep as FrameworkStep
from ..app import Settings
from ..schema.file_path import PathRestrictions
from ..utils.prompt import PromptHandler
from .job_scope import tool_limits


class StepSettings(Settings):
    allowed_paths: list[str] | None = None


class BaseStep(FrameworkStep):
    settings_model = StepSettings

    @cached_property
    def prompt(self):
        return PromptHandler.for_class(type(self), self.ctx.app.config.language)

    @property
    def allowed_paths(self):
        return PathRestrictions.combine(
            self.ctx.app.settings.allowed_paths, self.settings.allowed_paths, tool_limits.get().get("_allowed_paths")
        )
