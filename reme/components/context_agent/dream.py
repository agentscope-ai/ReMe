"""Maintain long-term preferences across sessions and projects."""

from ...core.registry import R
from .base import ContextAgent


@R.register("dream")
class DreamContextAgent(ContextAgent):
    def memory_dir(self, item):
        return self.config.workspace_path("global_dir")
