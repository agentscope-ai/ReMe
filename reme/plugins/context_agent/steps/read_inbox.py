"""A model can only read its current inputs."""

from reme.app import FlowError, register
from reme.core.job_scope import current_run
from reme.core.step import BaseStep


@register("read_inbox_step")
class ReadInboxStep(BaseStep):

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

    async def execute(self, ctx):
        run = current_run(ctx)
        if not run:
            raise FlowError("forbidden", "No batch is bound to this call")
        answer = await run.read()
        run.inbox_read = True
        return answer
