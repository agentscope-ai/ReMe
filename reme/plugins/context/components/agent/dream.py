"""Maintain long-term preferences across sessions and projects."""

from reme_app import register

from ..inbox import HarnessInbox
from .context import ContextAgent


@register("dream")
class DreamContextAgent(ContextAgent):
    inbox_class = HarnessInbox

    def memory_dir(self, item):
        return self.workspace_dirs.workspace_path("global_dir")
