"""Process-local receipts for reconnecting a foreground question to its original execution."""

import asyncio
from collections import OrderedDict
import json
from hashlib import sha256

from ....enumeration import ChunkEnum
from ....schema import StreamChunk
from ....utils.agent_transcript import TranscriptProjector


class ForegroundRequestUnavailable(ValueError):
    """The producer and its terminal receipt are no longer in this process."""


class TurnReceipt:
    """Keep the latest complete projection and wake every attached reader."""

    def __init__(self, query_hash=None):
        self.query_hash = query_hash
        self.latest = None
        self.changed = asyncio.Event()
        self.task = None
        self.finished = False
        self.error = None

    def notify(self):
        """Wake attached subscriptions after replacing their snapshot."""
        self.changed.set()
        self.changed = asyncio.Event()

    async def publish(self, chunk):
        """Replace the recoverable progress without blocking the producer."""
        self.latest = chunk
        self.notify()

    async def relay(self, emit):
        """Deliver the latest complete projection to one attached reader."""
        seen = None
        while True:
            changed, latest, finished = self.changed, self.latest, self.finished
            if latest is not None and latest is not seen:
                await emit(latest)
                seen = latest
            if finished:
                if self.error:
                    raise RuntimeError(self.error)
                return
            await changed.wait()


class ForegroundRequests:
    """Own model tasks independently of HTTP readers, retaining bounded terminal receipts."""

    def __init__(self):
        self.active = {}
        self.completed = OrderedDict()

    @property
    def tasks(self):
        """Expose running producers to runtime shutdown."""
        return {receipt.task for receipt in self.active.values()}

    def _finish(self, key, receipt):
        self.active.pop(key, None)
        receipt.task = None
        receipt.finished = True
        self.completed[key] = receipt
        if len(self.completed) > 128:
            self.completed.popitem(last=False)
        receipt.notify()

    @staticmethod
    def _interrupted(receipt):
        message = receipt.latest.chunk if receipt.latest else TranscriptProjector().message().model_dump(mode="json")
        if message["completed"] and message["outcome"] is not None:
            return
        items = [
            {**item, "status": "interrupted"} if item["status"] in {"running", "waiting"} else item
            for item in message["items"]
        ]
        receipt.latest = StreamChunk(
            chunk_type=ChunkEnum.DATA,
            chunk={**message, "completed": True, "outcome": "interrupted", "items": items},
        )

    def attach(self, key, query, *, resume, run):
        """Claim or recover one execution synchronously on the owning event loop."""
        fingerprint = sha256(json.dumps(query).encode()).digest()
        receipt = self.active.get(key) or self.completed.get(key)
        if receipt is not None:
            if receipt.query_hash is not None and receipt.query_hash != fingerprint:
                raise ValueError("request_id already belongs to a different query")
            return receipt
        if resume:
            raise ForegroundRequestUnavailable("Foreground request is unavailable. Check the conversation history.")
        receipt = TurnReceipt(fingerprint)

        def finished(task):
            if task.cancelled():
                self._interrupted(receipt)
            elif (error := task.exception()) is not None:
                receipt.error = str(error) or type(error).__name__
            self._finish(key, receipt)

        receipt.task = asyncio.create_task(run(receipt.publish))
        self.active[key] = receipt
        receipt.task.add_done_callback(finished)
        return receipt

    async def cancel(self, key):
        """Remember early cancellation so a delayed submit cannot revive the turn."""
        receipt = self.active.get(key)
        if receipt is not None:
            receipt.task.cancel()
            await asyncio.shield(asyncio.gather(receipt.task, return_exceptions=True))
        elif key not in self.completed:
            receipt = TurnReceipt()
            self._interrupted(receipt)
            self._finish(key, receipt)
