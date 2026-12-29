"""Give each plugin agent its own memory directory."""

from ..inbox.message import MessageInbox
from .context import ContextAgent


class PluginContextAgent(ContextAgent):
    inbox_class = MessageInbox

    async def _start(self):
        await super()._start()
        if not self.prompt.data.get("task", "").strip():
            raise ValueError(f"{type(self).__name__} must define a non-empty 'task' in its prompt YAML")

    def memory_dir(self, item):
        return self.workspace_dirs.workspace_path("plugin_dir").child(self.name)
