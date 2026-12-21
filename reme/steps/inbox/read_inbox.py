"""A model can only read its current inputs."""

from ...components.context_agent import ContextRun
from ...core.registry import R
from ..base_step import BaseStep


@R.register("read_inbox_step")
class ReadInboxStep(BaseStep):
    def get_description(self, scope=None):
        return self.prompt.prompt_format(
            "read_inbox_description",
            harness=scope is not None and scope.uses_harness,
            message=scope is not None and not scope.uses_harness,
        )

    async def execute(self):
        run = ContextRun.current(self)
        if not run or self.context.arguments:
            raise PermissionError("No batch is bound to this call")
        self.context.response.answer = {"items": await run.read()}
        # Only a successful tool call counts. Internal evidence checks also call run.read().
        run.opened = True
        return self.context.response
