"""Maintain one handoff per source session."""

from reme_app import register
from reme.plugins.context.schema.session import Session

from ..inbox import HarnessInbox
from .context import ContextAgent


@register("memory")
class MemoryContextAgent(ContextAgent):
    inbox_class = HarnessInbox

    def memory_dir(self, item):
        session = Session(*item["session_key"].split("/"))
        return self.workspace_dirs.workspace_path("session_dir").join((session.harness, session.session_id))
