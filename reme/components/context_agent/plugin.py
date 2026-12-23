"""Give each plugin agent its own memory directory."""

from ...core.registry import R
from ...schema.file_path import validate_portable_filename
from .base import ContextAgent


@R.register("plugin")
class PluginContextAgent(ContextAgent):
    def __init__(self, *, name, **kwargs):
        validate_portable_filename(name)
        super().__init__(name=name, **kwargs)

    def memory_dir(self, item):
        return self.config.workspace_path("plugin_dir").child(self.name)
