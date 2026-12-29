import asyncio
from collections import defaultdict
from contextlib import suppress
from contextvars import Context, copy_context
from copy import deepcopy
from dataclasses import dataclass, field

from ..schema.common import now, uid


@dataclass(frozen=True)
class RuntimeEvent:
    type: str
    app_name: str
    attributes: dict
    origin: dict = field(default_factory=dict)
    event_id: str = field(default_factory=uid)
    occurred_at: str = field(default_factory=now)
    schema_version: int = 1


class EventBus:
    def __init__(self, name, capacity=256):
        self.name = name
        self.listeners = defaultdict(list)
        self.queue = asyncio.Queue(capacity)
        self.dropped = self.failed = 0
        self.worker = None
        self.accepting = True

    def open(self):
        self.accepting = True

    def subscribe(self, kind, handler):
        self.listeners[kind].append(handler)
        return lambda: self.listeners[kind].remove(handler)

    def publish(self, kind, origin=None, **fields):
        if not self.accepting or not (self.listeners.get(kind) or self.listeners.get("*")):
            return
        if self.worker is None:
            self.worker = asyncio.create_task(self._consume(), context=Context())
        event = RuntimeEvent(kind, self.name, deepcopy(fields), deepcopy(origin or {}))
        try:
            self.queue.put_nowait((event, copy_context()))
        except asyncio.QueueFull:
            self.dropped += 1

    async def _consume(self):
        worker = asyncio.current_task()
        assert worker is not None
        while True:
            event, context = await self.queue.get()
            try:
                for handler in (*self.listeners.get(event.type, ()), *self.listeners.get("*", ())):
                    try:
                        task = asyncio.create_task(handler(event), context=context.copy())
                        await asyncio.wait_for(task, 2)
                    except (asyncio.CancelledError, Exception):
                        if not worker.cancelling():
                            self.failed += 1
                    # A listener can finish cleanup and return after receiving our cancellation.
                    if worker.cancelling():
                        return
            finally:
                self.queue.task_done()

    async def close(self):
        self.accepting = False
        worker = self.worker
        if worker is None:
            return
        try:
            with suppress(TimeoutError):
                await asyncio.wait_for(self.queue.join(), 2)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            self.worker = None
            self.dropped += self.queue.qsize()
            self.queue = asyncio.Queue(self.queue.maxsize)
