import asyncio
from collections import defaultdict
from contextlib import suppress
from contextvars import Context, copy_context
from copy import deepcopy

from ..schema import RuntimeEvent


class EventBus:
    def __init__(self, name, capacity=256):
        self.name = name
        self.listeners = defaultdict(list)
        self.queue = asyncio.Queue(capacity)
        self.dropped = self.failed = 0
        self.worker = None

    def subscribe(self, kind, handler):
        self.listeners[kind].append(handler)
        return lambda: self.listeners[kind].remove(handler)

    def publish(self, kind, origin=None, **fields):
        if not self.listeners.get(kind) and not self.listeners.get("*"):
            return
        if self.worker is None:
            self.worker = asyncio.create_task(self._consume(), context=Context())
        event = RuntimeEvent(kind, self.name, deepcopy(fields), deepcopy(origin or {}))
        try:
            self.queue.put_nowait((event, copy_context()))
        except asyncio.QueueFull:
            self.dropped += 1

    async def _consume(self):
        while True:
            event, context = await self.queue.get()
            try:
                for handler in (*self.listeners.get(event.type, ()), *self.listeners.get("*", ())):
                    try:
                        task = asyncio.create_task(handler(event), context=context.copy())
                        await asyncio.wait_for(task, 2)
                    except asyncio.CancelledError:
                        if self.worker is not None and self.worker.cancelling():
                            raise
                        self.failed += 1
                    except Exception:
                        self.failed += 1
            finally:
                self.queue.task_done()

    async def close(self):
        if self.worker:
            with suppress(TimeoutError):
                await asyncio.wait_for(self.queue.join(), 2)
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
            self.worker = None
            self.dropped += self.queue.qsize()
            self.queue = asyncio.Queue(self.queue.maxsize)
