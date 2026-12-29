import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generic, TypeVar

from ..core.access import Caller, current_caller
from ..schema import FlowError, JobChunk

if TYPE_CHECKING:
    from ..core.application import Application


RequestT = TypeVar("RequestT")


@dataclass
class JobContext(Generic[RequestT]):
    """Per-call state shared by Steps that accept the same request type."""

    app: "Application"
    request: RequestT
    metadata: dict
    execution: dict
    values: dict = field(default_factory=dict)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    queue: asyncio.Queue | None = None

    @property
    def caller(self) -> Caller | None:
        """Return the caller bound to the current invocation."""
        return current_caller.get()

    @property
    def paths(self):
        return self.app.paths

    def component_names(self, kind: str) -> tuple[str, ...]:
        return self.app.component_names(kind)

    async def component(self, kind: str, name: str = "default"):
        return await self.app.component(kind, name)

    @property
    def logger(self):
        return self.app.logger

    @property
    def config(self):
        return self.app.config

    @property
    def tasks(self):
        return TaskClient(self)

    async def emit(self, value):
        if self.queue is not None:
            chunk = JobChunk(data=value)
            try:
                chunk.model_dump(mode="json")
            except (TypeError, ValueError):
                raise FlowError("invalid_result", "Step emitted a non-serializable value") from None
            await self.queue.put(chunk)


class TaskClient:
    def __init__(self, ctx):
        self.ctx = ctx

    async def submit(self, name, *, args):
        ctx = self.ctx
        if not ctx.app.daemon:
            raise FlowError("daemon_unavailable")
        return await ctx.app.daemon.submit(name, args, caller=ctx.caller)

    async def active(self):
        if not self.ctx.app.daemon:
            raise FlowError("daemon_unavailable")
        return await self.ctx.app.daemon.active_tasks()
