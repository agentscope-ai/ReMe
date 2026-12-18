"""Use the standard Context Agent tools and the effective finance task."""

from reme.components.context_agent import ContextAgent

from .connector import now


class FinanceAgent(ContextAgent):
    def instructions(self, path, task):
        tools = super().instructions(path, "")
        return f"{tools}\n当前北京时间 {now().isoformat()}。\n\n# 本轮任务（优先遵守）\n{task.strip()}"

    async def reply(self, run):
        reply = await super().reply(run)
        if reply["status"] == "completed" and not run.opened:
            raise ValueError("Finance Agent completed without reading its batch")
        return reply
