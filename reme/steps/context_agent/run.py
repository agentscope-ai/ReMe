"""Process a snapshot of eligible Inbox entries with its configured Context Agent."""

from ...components.context_agent import ContextAgent
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("run_context_agent_step")
class RunContextAgentStep(BaseStep):
    config_keys = frozenset()
    context_agent = Ref(ContextAgent, ComponentEnum.CONTEXT_AGENT)

    async def execute(self):
        agent = self.context_agent
        result = await agent.run(self.context.get("_allowed_paths"))
        self.context.response.answer = {"agent_name": agent.name, "status": result}
        self.context.response.success = result not in ("failed", "interrupted")
        return self.context.response
