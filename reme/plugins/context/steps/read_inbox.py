"""A model can only read its current inputs."""

from copy import deepcopy

from reme_app import FlowError, register
from reme_app.utils import PromptHandler
from reme.core.tools import current_run
from reme.core import BaseStep


def inbox_description(
    prompt: PromptHandler, *, harness: bool, agent_prompt: PromptHandler | None = None, has_parts=False
):
    """Describe a batch before adding its selected Skill metadata."""
    text = prompt.prompt_format("read_inbox_description", harness=harness, message=not harness)
    if has_parts:
        text += "\n" + prompt.get_prompt("read_inbox_parts")
    if agent_prompt and "input_description" in agent_prompt.data:
        text += "\n\n" + agent_prompt.get_prompt("input_description")
    return text


@register("read_inbox_step")
class ReadInboxStep(BaseStep):

    @classmethod
    def description_for(cls, run):
        """Describe the inputs selected for this batch without constructing a Step."""
        agent = run.agent
        prompt = PromptHandler.for_class(cls, agent.app.config.language)
        description = inbox_description(
            prompt, harness=agent.uses_harness, agent_prompt=agent.prompt, has_parts=run.has_parts
        )
        if run.skills:
            intro = agent.prompt.get_prompt("skill_instructions")
            entries = [
                f"- name: {skill.name}\n  description: {skill.description}\n  path: {skill.path}"
                for skill in run.skills
            ]
            description = "\n\n".join((description, intro, *entries))
        return description

    async def execute(self, ctx):
        run = current_run(ctx)
        if not run:
            raise FlowError("forbidden", "No batch is bound to this call")
        return deepcopy(run.parts.answer)
