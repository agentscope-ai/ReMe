"""Keep selected inputs ready until the agent finishes successfully."""

import asyncio
import json
from abc import abstractmethod
from dataclasses import dataclass
from time import time
from uuid import uuid4

from ..file_system.records import existing, update_json, writable
from .base import BaseInbox


class _BatchControl:
    """Serialize agent.json changes with batch selection and cancellation."""

    def __init__(self, inbox):
        self.file_system = inbox.file_system
        self.path = inbox.root.child("agent.json")
        self.scope = writable(self.path)
        self.lock = asyncio.Lock()
        self.running = None
        self.settings = {}

    @property
    def enabled(self) -> bool:
        return self.settings.get("enabled", True)

    @staticmethod
    def _validate(settings):
        if not isinstance(settings, dict) or not isinstance(settings.get("enabled", True), bool):
            raise ValueError("Expected an agent.json object with a boolean enabled flag")

    async def load(self):
        async with self.file_system.files(scope=self.scope) as files:
            blob = await existing(files, self.path)
            settings = json.loads(blob.data) if blob else {}
            self._validate(settings)
            self.settings = settings

    async def update_locked(self, change):
        """With the control lock held, publish settings only after a versioned write succeeds."""

        def apply(settings):
            self._validate(settings)
            settings.setdefault("enabled", self.enabled)
            result = change(settings)
            return settings, result

        async with self.file_system.files(scope=self.scope) as files:
            self.settings, result = await update_json(files, self.path, apply)
        return result

    async def switch(self, enabled):
        async with self.lock:
            if enabled == self.enabled:
                return
            await self.update_locked(lambda settings: settings.update(enabled=enabled))
            if enabled or self.running is None:
                return
            task = self.running
            task.cancel()
        # Let the cancelled task finish outside the lock used for acknowledgement.
        await asyncio.gather(task, return_exceptions=True)


@dataclass(frozen=True)
class Delivery:
    """One indivisible queue entry, or a sampled observation without a receipt."""

    ref: dict | None
    items: list[dict]


def encoded_items(items):
    # Match Response.tool_content, including the envelope, escaping and separators.
    return json.dumps({"items": items}, ensure_ascii=False, allow_nan=False).encode()


class BatchInbox(BaseInbox):
    def __init__(self, *, min_items=5, max_wait_seconds=3600, batch_size=5, batch_max_bytes=32768, **kwargs):
        super().__init__(**kwargs)
        for name, value in (
            ("min_items", min_items),
            ("max_wait_seconds", max_wait_seconds),
            ("batch_size", batch_size),
            ("batch_max_bytes", batch_max_bytes),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if batch_size > 5 or batch_max_bytes > 32 * 1024:
            raise ValueError("An Inbox batch may contain at most 5 items and 32768 bytes")
        self.min_items = min_items
        self.max_wait_seconds = max_wait_seconds
        self.batch_size = batch_size
        self.batch_max_bytes = batch_max_bytes

    async def _start(self):
        await super()._start()
        self.control = _BatchControl(self)
        await self.control.load()

    async def state(self):
        async with self.mutex, self.files() as files:
            blob = await existing(files, self.state_path)
            return json.loads(blob.data) if blob else {}

    async def update_state(self, change):
        async with self.mutex, self.files() as files:
            return await update_json(files, self.state_path, change)

    @staticmethod
    def enqueue(state, item):
        state.setdefault("ready", []).append({"id": uuid4().hex, "queued_at": time(), "item": item})

    async def snapshot(self, destination):
        """Freeze eligible groups by their actual memory directory, in arrival order."""

        def select(state):
            groups = {}
            ready = []
            for ref in state.get("ready", []):
                path = destination(ref["item"])
                if path is None:
                    # An unbound project turn is intentionally ignored.
                    self.record_ack(state, ref["item"])
                    continue
                ready.append(ref)
                groups.setdefault(path, []).append(ref)
            if "ready" in state:
                state["ready"] = ready
            selected = {}
            cutoff = time() - self.max_wait_seconds
            for path, refs in groups.items():
                if len(refs) < self.min_items and not any(r.get("admitted") or r["queued_at"] <= cutoff for r in refs):
                    continue
                if self.min_items > 1:
                    # A failed tail must remain runnable after earlier batches were acknowledged.
                    for ref in refs:
                        ref["admitted"] = True
                selected[path] = refs
            return selected

        async with self.control.lock:
            if not self.control.enabled or self.control.running:
                return {}
            return await self.update_state(select)

    @abstractmethod
    def deliveries(self, refs):
        """Yield frozen inputs for this snapshot, without polling for more."""

    @abstractmethod
    async def read(self, refs, **options):
        """Revalidate a selected batch when a tool opens it."""

    async def batches(self, deliveries):
        """Pack complete deliveries. An oversized delivery is streamed separately."""
        batch, items = [], []
        async for delivery in deliveries:
            candidate = [*items, *delivery.items]
            if batch and (len(candidate) > self.batch_size or len(encoded_items(candidate)) > self.batch_max_bytes):
                yield batch
                batch, items = [], []
            batch.append(delivery)
            items.extend(delivery.items)
            if len(items) >= self.batch_size:
                yield batch
                batch, items = [], []
        if batch:
            yield batch

    async def ack(self, refs):
        ids = {ref["id"] for ref in refs}

        def commit(state):
            ready = []
            for ref in state["ready"]:
                if ref["id"] in ids:
                    self.record_ack(state, ref["item"])
                else:
                    ready.append(ref)
            state["ready"] = ready

        async with self.control.lock:
            if not self.control.enabled:
                raise PermissionError("Agent disabled")
            await self.update_state(commit)

    def record_ack(self, state, item):
        """Backends with replayable sources retain deduplication receipts."""

    async def has_pending(self):
        return bool((await self.state()).get("ready"))
