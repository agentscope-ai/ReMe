"""Control the Context Agents selected by this deployment."""

from typing import Annotated

from pydantic import Field

from reme_app import FlowError, register
from reme_app.schema import Actions
from reme.core.tools import current_run
from reme.core import BaseStep, StepSettings

from ..components.agent.context import ContextAgent

Name = Annotated[str, Field(pattern=r"\S")]

AgentName = Annotated[
    Name, Field(description="Configured agent name.", json_schema_extra={"description_zh": "已配置的助手名称。"})
]
Task = Annotated[
    Name,
    Field(
        description="Complete Markdown task template.",
        json_schema_extra={"description_zh": "完整的 Markdown 任务模板。"},
    ),
]
_AGENT = {"agent_name": AgentName}
ManageAgentRequest = Actions(
    "Agent",
    list={"agent_name": (AgentName | None, None)},
    enable=_AGENT,
    disable=_AGENT,
    get_task=_AGENT,
    reset_task=_AGENT,
    update_task={**_AGENT, "task": Task},
)


class AgentScope(StepSettings):
    agent_names: list[str] | None = None


async def _status(agent):
    control = agent.control
    return {
        "agent_name": agent.name,
        "enabled": control.enabled,
        "running": control.running is not None,
        "has_pending": await agent.inbox.has_pending(),
    }


@register("manage_agent_step")
class ManageAgentStep(BaseStep):
    input_model = ManageAgentRequest
    settings_model = AgentScope

    async def execute(self, ctx):
        self.ctx = ctx
        if self.allowed_paths is not None or current_run(ctx):
            raise FlowError("forbidden", "Managing an agent requires its full workspace")
        allowed = self.settings.agent_names
        names = ctx.component_names("context_agent")
        if allowed is not None:
            names = [name for name in names if name in allowed]
        request = ctx.request
        name = request.agent_name
        if request.action == "list" and name is None:
            result = []
            for key in names:
                agent = await ctx.component("context_agent", key)
                if isinstance(agent, ContextAgent):
                    result.append(await _status(agent))
            return result
        agent = await ctx.component("context_agent", name) if name in names else None
        if not isinstance(agent, ContextAgent):
            raise FlowError("not_found", "Unknown Context Agent")
        if request.action == "list":
            return [await _status(agent)]
        if request.action in ("enable", "disable"):
            await agent.control.switch(request.action == "enable")
            if agent.control.enabled:
                agent.wake()
            return await _status(agent)
        task = await agent.manage_task(request.action, task=getattr(request, "task", None))
        return {"agent_name": name, **task}
