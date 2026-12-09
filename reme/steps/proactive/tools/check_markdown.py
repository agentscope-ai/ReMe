"""Expose the active run's scoped Markdown checks to its Agent."""

import asyncio

from ..base import BaseAgentStep
from ....core.registry import R


@R.register("check_markdown_step")
class CheckMarkdownStep(BaseAgentStep):
    """The framework binds the profile, scope and output paths, not the model."""

    async def execute(self):
        if self.parameters():
            raise ValueError("check_markdown takes no arguments")
        runtime = await self.agent_manager.resolve(self.context.get("_agent_name"))
        if (
            runtime.active_run is None
            or self.context.get("_run_id") != runtime.active_run["run_id"]
            or runtime.markdown_run is None
        ):
            raise ValueError("Markdown checking requires the active background round")
        self.require_paths(runtime.markdown_run.root)
        self.context.response.answer = await asyncio.to_thread(runtime.markdown_run.check)
        return self.context.response
