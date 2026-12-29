"""Process a snapshot of eligible Inbox entries with its configured Context Agent."""

from reme_app import FlowError, Ref, register
from reme.core import BaseStep

from ..components.agent.context import ContextAgent


@register("run_context_agent_step")
class RunContextAgentStep(BaseStep):
    context_agent = Ref(ContextAgent)

    async def execute(self, ctx):
        self.ctx = ctx
        agent = self.context_agent
        try:
            result = await agent.run(self.allowed_paths)
        except (ValueError, PermissionError) as exc:
            raise FlowError("agent_failed", str(exc)) from exc
        if result in ("failed", "interrupted"):
            raise FlowError("agent_failed", f"{agent.name}: {result}")
        return {"agent_name": agent.name, "status": result}
