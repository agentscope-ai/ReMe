"""Manage the Context Agents loaded by this application."""

from ...components.context_agent import ContextAgent
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


async def _status(agent: ContextAgent) -> dict:
    inbox = agent.inbox
    control = inbox.control
    return {
        "agent_name": agent.name,
        "enabled": control.enabled,
        "running": control.running is not None,
        "has_pending": await inbox.has_pending(),
    }


@R.register("manage_agent_step")
class ManageAgentStep(BaseStep):
    async def execute(self):
        if self.context.get("_allowed_paths") is not None:
            raise PermissionError("Managing an agent requires its full workspace")

        agents = self.app_context.components.get(ComponentEnum.CONTEXT_AGENT, {})
        if "agent_names" in self.kwargs:
            allowed = self.kwargs["agent_names"]
            if not isinstance(allowed, list) or not all(isinstance(name, str) for name in allowed):
                raise ValueError("agent_names must be a list of Context Agent names")
            agents = {name: agents[name] for name in allowed if name in agents}
        action = self.context["action"]
        name = self.context.get("agent_name")
        response = self.context.response
        if action == "list" and name is None:
            response.answer = [await _status(agent) for agent in agents.values()]
            return response

        agent = agents.get(name)
        if agent is None:
            raise ValueError(f"Unknown Context Agent: {name}")
        if action == "list":
            response.answer = [await _status(agent)]
        elif action in ("enable", "disable"):
            await agent.inbox.control.switch(action == "enable")
            if agent.inbox.control.enabled:
                agent.inbox.wake()
            response.answer = await _status(agent)
        else:
            if action == "update_task":
                await agent.set_task(self.context["task"])
            elif action == "reset_task":
                await agent.set_task(None)
            task, source = await agent.get_task()
            response.answer = {"agent_name": name, "source": source, "task": task}
        return response
