"""Maintain long-term preferences across sessions and projects."""

from reme.app import register
from reme.plugins.context_agent.components.agent.base import ContextAgent


@register("dream")
class DreamContextAgent(ContextAgent):
    def memory_dir(self, item):
        return self.workspace_dirs.workspace_path("global_dir")
