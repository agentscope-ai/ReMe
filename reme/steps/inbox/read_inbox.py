"""A model can only read its current inputs."""

from ...components.context_agent.control import current_run
from ...core.registry import R
from ..base_step import BaseStep


@R.register("read_inbox_step")
class ReadInboxStep(BaseStep):
    async def execute(self):
        run = current_run(self)
        if not run or self.context.arguments:
            raise PermissionError("No batch is bound to this call")
        self.context.response.answer = {"items": await run.read()}
        return self.context.response
