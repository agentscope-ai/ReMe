"""Maintain long-term preferences across sessions and projects."""

from ...core.registry import R
from ...schema.file_path import RemePath
from .base import ContextAgent


@R.register("dream")
class DreamContextAgent(ContextAgent):
    def target(self, items):
        root = RemePath.from_relative(self.config.global_dir)
        return root.child("OVERVIEW.md"), {"topic_name": "global"}
