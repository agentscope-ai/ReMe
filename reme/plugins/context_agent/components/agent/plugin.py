"""Give each plugin agent its own memory directory."""

from reme.core.schema.file_path import validate_portable_filename

from .base import ContextAgent


class PluginContextAgent(ContextAgent):
    plugin_owned = True

    def __init__(self, *, name, **kwargs):
        validate_portable_filename(name)
        super().__init__(name=name, **kwargs)

    async def _start(self):
        await super()._start()
        if not self.prompt.data.get("task", "").strip():
            raise ValueError(f"{type(self).__name__} must define a non-empty 'task' in its prompt YAML")

    def memory_dir(self, item):
        return self.workspace_dirs.workspace_path("plugin_dir").child(self.name)
