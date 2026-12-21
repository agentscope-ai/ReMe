"""Maintain one handoff per source session."""

from ...core.registry import R
from ...schema.file_path import RemePath
from . import overviews
from .base import ContextAgent


@R.register("memory")
class MemoryContextAgent(ContextAgent):
    def target(self, items):
        sessions = {(item["harness"], item["session_id"]) for item in items}
        if len(sessions) != 1:
            raise ValueError("Auto Memory requires a single session")
        root = RemePath.from_relative(self.config.auto_memory_dir)
        path = root.join(sessions.pop()).child("OVERVIEW.md")
        return path, overviews.identity(self.config, path)
