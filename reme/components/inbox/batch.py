"""Keep selected inputs ready until the agent finishes successfully."""

import asyncio
import json
from abc import abstractmethod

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


class BatchInbox(BaseInbox):
    async def _start(self):
        await super()._start()
        self.control = _BatchControl(self)
        await self.control.load()

    async def state(self):
        async with self.files() as files:
            blob = await existing(files, self.state_path)
            return json.loads(blob.data) if blob else {}

    async def update_state(self, change):
        async with self.mutex, self.files() as files:
            return await update_json(files, self.state_path, change)

    @abstractmethod
    def select(self, state, match_project):
        """Pick the next inputs in readiness order."""

    @abstractmethod
    async def read_items(self, refs):
        """Expand the selected input references."""

    async def take(self, *, match_project=None):
        async with self.control.lock:
            if not self.control.enabled or self.control.running:
                return []
            return await self.update_state(lambda state: self.select(state, match_project))

    async def take_batch(self, *, match_project=None):
        """Return the exact references and inputs for one agent invocation."""
        refs = await self.take(match_project=match_project)
        return refs, await self.read(refs) if refs else []

    async def read(self, refs, **options):
        if not self.control.enabled:
            raise PermissionError("Agent disabled")
        return await self.read_items(refs, **options)

    async def ack(self, refs):
        def commit(state):
            ready = state.get("ready", [])
            for item in refs:
                if item in ready:
                    ready.remove(item)
                    self.record_ack(state, item)

        async with self.control.lock:
            if self.control.enabled:
                await self.update_state(commit)

    @abstractmethod
    def record_ack(self, state, item):
        """Release an acknowledged input in the same write that removes its reference."""

    async def has_pending(self):
        state = await self.state()
        return bool(state.get("ready"))
