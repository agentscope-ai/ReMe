"""Inputs and completion state for one Context Agent batch."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

from reme.core.schema.file_path import PathGrant, RemePath
from reme.plugins.context.schema.inbox import ExpiredSession
from reme.plugins.file_system import CallScope, ReadOnlyTree

from ..skill_catalog import Skill
from ..skill_catalog.base import SKILL_ROOT
from .parts import InboxParts

if TYPE_CHECKING:
    from .context import ContextAgent


@dataclass(eq=False)
class ContextRun:
    """One batch and its temporary input files."""

    agent: "ContextAgent"
    refs: list
    path: RemePath
    query: str
    allowed: list | None
    inputs: list
    skills: tuple[Skill, ...]
    long_lines: dict[str, bytes]

    def __post_init__(self):
        self.run_id = uuid4().hex
        self.model_completed = False
        self.parts = InboxParts(self.agent, self.run_id, self.inputs, self.long_lines)
        trees = {}
        if self.skills:
            trees[SKILL_ROOT] = {skill.path: skill.blob for skill in self.skills}
        if self.parts.blobs:
            trees[self.parts.root] = self.parts.blobs
        self.files = None
        if trees:
            sources = {self.parts.root: self.parts.sources} if self.parts.sources else {}
            self.files = CallScope(
                read_paths=[PathGrant(skill.path, recursive=False) for skill in self.skills],
                snapshot=ReadOnlyTree(self.agent.file_system.storage, trees, sources=sources),
            )

    def input_paths(self):
        """Include the original sources of temporary copies."""
        yield from (skill.path for skill in self.skills)
        if self.parts.blobs:
            yield self.parts.root
            yield from self.parts.sources

    @property
    def has_parts(self) -> bool:
        """Whether the inbox requires separate reads of oversized input."""
        return "parts" in self.parts.answer

    def validate(self):
        agent = self.agent
        control = agent.control
        if not control.enabled or control.stopping is not None or agent.active is not self or not agent.is_current():
            raise PermissionError("Inactive context task")

    @asynccontextmanager
    async def verified(self):
        """Keep the selected turns stable while Context records a receipt or reminder."""
        self.validate()
        if not self.agent.uses_harness:
            yield
            return
        async with self.agent.file_system.guard_resources():
            try:
                # The inbox checks turn identity. Image availability can change independently.
                await self.agent.inbox.read(self.refs, verify_only=True)
            except ExpiredSession as exc:
                raise PermissionError("Input evidence expired") from exc
            self.validate()
            yield
