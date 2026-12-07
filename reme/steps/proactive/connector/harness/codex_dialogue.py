"""Codex rollout parsing plugged into the common Harness workflow."""

import os
from pathlib import Path

from .base import BaseHarnessConnectorStep
from ._codex_index import CodexDialogueIndex
from .....core.registry import R


@R.register("codex_trace_step")
class CodexTraceStep(BaseHarnessConnectorStep):
    """Collect dialogue, tool calls, results and images from Codex rollouts."""

    source = "codex_trace"
    dialogue_source = "codex_dialogue"
    index_class = CodexDialogueIndex

    def __init__(self, codex_home=None, **kwargs):
        super().__init__(**kwargs)
        self.source_root = Path(codex_home or os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "sessions"


@R.register("codex_dialogue_step")
class CodexDialogueStep(CodexTraceStep):
    """Run the two Steps for configurations using the original single backend."""

    source = "codex_dialogue"

    async def execute(self):
        return await self.run_dialogue(CodexTraceStep)


@R.register("codex_dialogue_init_step")
class CodexDialogueInitStep(CodexTraceStep):
    """Establish source cursors without importing existing dialogue."""

    async def execute(self):
        return await self.initialize()
