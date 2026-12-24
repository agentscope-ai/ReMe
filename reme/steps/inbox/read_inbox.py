"""A model can only read its current inputs."""

from ...components.context_agent import ContextRun
from ...core.registry import R
from ..base_step import BaseStep


@R.register("read_inbox_step")
class ReadInboxStep(BaseStep):
    config_keys = frozenset()

    def get_description(self, scope=None):
        description = self.prompt.prompt_format(
            "read_inbox_description",
            harness=scope is not None and scope.uses_harness,
            message=scope is not None and not scope.uses_harness,
        )

        if scope is not None and scope.active and scope.active.parts.paths:
            description += "\n" + self.prompt.get_prompt("read_inbox_parts")
        if scope is not None and "input_description" in scope.prompt.data:
            return description + "\n\n" + scope.prompt.get_prompt("input_description")
        return description

    async def execute(self):
        run = ContextRun.current(self)
        if not run or self.context.arguments:
            raise PermissionError("No batch is bound to this call")
        self.context.response.answer = await run.read()
        # Only a successful tool call counts. Internal evidence checks also call run.read().
        run.inbox_read = True
        return self.context.response
