"""Maintain one handoff per source session."""

from reme.app import register
from reme.plugins.connector_harness.sessions.identity import Session
from reme.plugins.context_agent.components.agent.base import ContextAgent


@register("memory")
class MemoryContextAgent(ContextAgent):
    def memory_dir(self, item):
        session = Session(*item["session_key"].split("/"))
        return self.workspace_dirs.workspace_path("session_dir").join((session.harness, session.session_id))
