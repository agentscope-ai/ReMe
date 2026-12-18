"""Manage status and task overrides for agents authorized by the configured Job."""

from ...components.context_agent import ContextAgent
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("manage_agent_step")
class ManageAgentStep(BaseStep):
    context_agent = Ref(ContextAgent, ComponentEnum.CONTEXT_AGENT)

    async def execute(self):
        action = self.context["action"]
        selected = self.context.get("agent_name")
        allowed = self.kwargs["agent_names"]
        if self.context.get("_allowed_paths") is not None:
            raise PermissionError("Managing an agent requires its full workspace")
        if selected and selected not in allowed or not selected and action != "list":
            raise PermissionError("Unknown or unauthorized agent")
        if action in ("get_task", "update_task", "reset_task"):
            agent = type(self).context_agent.named(self, selected)
            if action == "update_task":
                await agent.set_task(self.context["task"])
            elif action == "reset_task":
                await agent.set_task(None)
            task, source = await agent.get_task()
            self.context.response.answer = {"agent_name": selected, "source": source, "task": task}
            return self.context.response

        results = []
        for name in [selected] if selected else allowed:
            target = type(self).context_agent.named(self, name)
            inbox = target.inbox
            control = inbox.control
            if action in ("enable", "disable"):
                await control.switch(action == "enable")
                if control.enabled:
                    inbox.wake()
            results.append(
                {
                    "agent_name": name,
                    "enabled": control.enabled,
                    "running": control.running is not None,
                    "has_pending": await inbox.has_pending(),
                }
            )
        self.context.response.answer = results if action == "list" else results[0]
        return self.context.response
