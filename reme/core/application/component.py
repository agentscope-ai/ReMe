"""Workspace resources shared by ReMe components."""

from reme_app import BaseComponent as FrameworkComponent

from ..workspace import WorkspaceDirectories


class BaseComponent(FrameworkComponent):
    """ReMe directory conventions for managed and standalone components."""

    @property
    def workspace_dirs(self):
        return self.app.config.workspace if self.app else WorkspaceDirectories()
