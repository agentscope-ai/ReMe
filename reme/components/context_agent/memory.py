"""Maintain one handoff per source session."""

from ...core.registry import R
from ...schema.context import Session
from .base import ContextAgent


@R.register("memory")
class MemoryContextAgent(ContextAgent):
    def memory_dir(self, item):
        session = Session(*item["session_key"].split("/"))
        return self.config.workspace_path("session_dir").join((session.harness, session.session_id))
