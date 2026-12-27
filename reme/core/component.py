"""Workspace resources shared by ReMe components."""

import logging
from pathlib import Path

from pydantic import ConfigDict

from ..app import BaseComponent as FrameworkComponent
from ..app import Settings
from ..schema.application_config import WorkspaceDirectories


class Options(Settings):
    """SDK-specific settings are checked by the backend that accepts them."""

    model_config = ConfigDict(extra="allow")


class BaseComponent(FrameworkComponent):
    """A managed component with access to ReMe workspace directories."""

    settings_model = Options

    def __init__(self, *, name=None, backend="", app_context=None, settings=None):
        super().__init__(name=name or type(self).__name__, backend=backend, settings=settings)
        self.app = app_context
        self.logger = app_context.logger if app_context else logging.getLogger("reme")

    @property
    def workspace_path(self):
        return self.app.paths.workspace if self.app else Path.cwd()

    @property
    def workspace_dirs(self):
        return self.app.settings if self.app else WorkspaceDirectories()

    @property
    def agent_root(self):
        return self.workspace_path / self.workspace_dirs.agent_dir
