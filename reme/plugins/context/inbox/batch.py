"""Keep selected inputs ready until the agent finishes successfully."""

import asyncio
import json
from abc import abstractmethod
from dataclasses import dataclass
from hashlib import blake2s
from time import time
from uuid import uuid4

from reme.plugins.file_system.records import existing, update_json, writable
from reme.schema.file_system import FileSystemError

from .base import BaseInbox


class _BatchControl:
    """Serialize agent.json changes with batch selection and cancellation."""

    def __init__(self, inbox):
        self.file_system = inbox.file_system
        self.path = inbox.root.child("agent.json")
        self.scope = writable(self.path)
        self.lock = asyncio.Lock()
        self.running = None
        self.stopping = None
        self.settings_model = inbox.control_model
        self.settings = self.settings_model()

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    async def load(self):
        async with self.file_system.files(scope=self.scope) as files:
            blob = await existing(files, self.path)
            if blob:
                self.settings = self.settings_model.model_validate_json(blob.data)

    async def update_locked(self, change):
        """With the control lock held, publish settings only after a versioned write succeeds."""

        def apply(record):
            settings = self.settings_model.model_validate(record)
            change(settings)
            updated = self.settings_model.model_validate(settings.model_dump())
            record.update(updated.model_dump())
            return updated

        async with self.file_system.files(scope=self.scope) as files:
            self.settings = await update_json(files, self.path, apply)

    async def switch(self, enabled):
        def change(settings):
            settings.enabled = enabled

        async with self.lock:
            await self.update_locked(change)
            if enabled or self.running is None:
                return
            task = self.running
            cancel = self.stopping is not task
            self.stopping = task
        # A subsequent enable must not change why this particular task stopped.
        if cancel:
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@dataclass(frozen=True)
class Delivery:
    """One indivisible queue entry, or a sampled observation without a receipt."""

    ref: dict | None
    items: list[dict]
    end_batch: bool = False
    long_lines: dict[str, bytes] | None = None


def encoded_items(items):
    # Match Response.tool_content, including the envelope, escaping and separators.
    return json.dumps({"items": items}, ensure_ascii=False, allow_nan=False).encode()


def _payload(item):
    # Preserve JSON types (true and 1 compare equal in Python) and ignore key order.
    return json.dumps(item, sort_keys=True, ensure_ascii=False, allow_nan=False)


class BatchInbox(BaseInbox):
    uses_harness = False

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

    def check_capacity(self, state):
        # The versioned write already enforces both write limits. Only check
        # readability separately when it can be more restrictive.
        limits = self.file_system.limits
        if limits.max_total_read_bytes < min(limits.max_file_bytes, limits.max_total_write_bytes):
            size = len(json.dumps(state, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())
            if size > limits.max_total_read_bytes:
                raise FileSystemError("limit_exceeded", "max_total_read_bytes exceeded")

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
                if self.min_items == 1:
                    selected[path] = refs
                    continue
                # A group may span many model calls. A prior partial acknowledgement
                # pins its tail, so arrivals cannot inherit the old admission.
                group = blake2s(str(path).encode(), digest_size=16).hexdigest()
                end = next((i for i, r in enumerate(refs, 1) if r.get("admitted") == group), None)
                if end is not None:
                    refs = refs[:end]
                elif len(refs) < self.min_items and all(r["queued_at"] > cutoff for r in refs):
                    continue
                # Share the frozen IDs in memory. A deferred input can precede
                # the last delivery, so the original tail may be consumed first.
                boundary = (group, tuple(ref["id"] for ref in refs))
                selected[path] = [dict(ref, boundary=boundary) for ref in refs]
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
            if batch and (
                delivery.long_lines
                or len(candidate) > self.batch_size
                or len(encoded_items(candidate)) > self.batch_max_bytes
            ):
                yield batch
                batch, items = [], []
            batch.append(delivery)
            items.extend(delivery.items)
            if delivery.long_lines or delivery.end_batch or len(items) >= self.batch_size:
                yield batch
                batch, items = [], []
        if batch:
            yield batch

    def already_acked(self, state, item):
        """Only a durable source receipt can explain a missing queue entry."""
        return False

    def matches_selection(self, state, refs):
        """Compare payloads by queue ID, ignoring admission flags and queue timestamps."""
        selected = {ref["id"]: ref["item"] for ref in refs}
        if len(selected) != len(refs):
            return False
        missing = set(selected)
        for current in state.get("ready", []):
            key = current["id"]
            if key not in selected:
                continue
            if key not in missing or _payload(current["item"]) != _payload(selected[key]):
                return False
            missing.remove(key)
        return all(self.already_acked(state, selected[key]) for key in missing)

    def remove(self, state, refs, *, acknowledge):
        """Persist one cutoff per partially consumed group in the same update as removal."""
        ids = {ref["id"] for ref in refs}
        boundaries = dict(ref["boundary"] for ref in refs if "boundary" in ref)
        ready = []
        for ref in state.get("ready", []):
            if ref["id"] in ids:
                if acknowledge:
                    self.record_ack(state, ref["item"])
                continue
            ready.append(ref)
        if boundaries:
            remaining = {ref["id"]: ref for ref in ready}
            for group, members in boundaries.items():
                for key in reversed(members):
                    if key in remaining:
                        remaining[key]["admitted"] = group
                        break
        state["ready"] = ready

    async def ack(self, refs):
        refs = tuple(refs)

        def commit(state):
            # update_json can replay this callback after a version conflict. Validate
            # the entire selection on each attempt before recording even one receipt.
            if not self.matches_selection(state, refs):
                raise PermissionError("Batch input changed or already released")
            self.remove(state, refs, acknowledge=True)

        async with self.control.lock:
            if not self.control.enabled:
                raise PermissionError("Agent disabled")
            await self.update_state(commit)

    def record_ack(self, state, item):
        """Backends with replayable sources retain deduplication receipts."""

    async def has_pending(self):
        return bool((await self.state()).get("ready"))
