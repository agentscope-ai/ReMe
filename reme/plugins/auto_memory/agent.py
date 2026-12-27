"""Maintain one handoff per source session."""

from reme.app import register
from reme.plugins.context_agent.base import ContextAgent
from reme.schema.context import Session


@register("memory")
class MemoryContextAgent(ContextAgent):
    def memory_dir(self, item):
        session = Session(*item["session_key"].split("/"))
        return self.config.workspace_path("session_dir").join((session.harness, session.session_id))
