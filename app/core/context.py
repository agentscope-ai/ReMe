import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..schema import StreamChunk

if TYPE_CHECKING:
    from .application import Application


@dataclass
class RuntimeContext:
    app: "Application"
    request: object
    metadata: dict
    execution: dict
    values: dict = field(default_factory=dict)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    queue: asyncio.Queue | None = None

    @property
    def logger(self):
        return self.app.logger

    @property
    def settings(self):
        return self.app.settings

    @property
    def tasks(self):
        from ..task.client import TaskClient

        return TaskClient(self)

    async def emit(self, value):
        if self.queue is not None:
            await self.queue.put(StreamChunk(data=value))
