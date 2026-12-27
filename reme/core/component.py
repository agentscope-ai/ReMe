"""Workspace resources shared by ReMe components."""

from ..app import BaseComponent as FrameworkComponent
from ..app.core.dependencies import refs
from ..schema.application_config import WorkspaceDirectories


class BaseComponent(FrameworkComponent):
    """ReMe directory conventions for managed and standalone components."""

    def __init__(self, *, name=None, backend="", settings=None, **kwargs):
        # Standalone Python callers can supply settings alongside running dependencies.
        dependencies = {key: kwargs.pop(key) for key in refs(type(self)) if key in kwargs}
        if settings is not None and kwargs:
            raise TypeError(f"Unexpected component arguments: {sorted(kwargs)}")
        super().__init__(
            name=name or type(self).__name__,
            backend=backend,
            settings=settings if settings is not None else kwargs,
            **dependencies,
        )

    @property
    def workspace_dirs(self):
        return self.app.settings if self.app else WorkspaceDirectories()

    @property
    def agent_root(self):
        return self.paths.workspace / self.workspace_dirs.agent_dir
