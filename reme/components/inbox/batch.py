"""Keep selected inputs ready until the agent finishes successfully."""

import json
from abc import abstractmethod
from datetime import UTC, datetime

from ..context_agent.control import Control
from ..file_system.records import existing
from .base import BaseInbox


class BatchInbox(BaseInbox):
    async def _start(self):
        await super()._start()
        self.control = Control(self)
        await self.control.load()

    async def state(self):
        async with self.files() as files:
            blob = await existing(files, self.state_path)
            return json.loads(blob.data) if blob else {}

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
            return await self.update(self.state_path, lambda state: self.select(state, match_project))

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
                await self.update(self.state_path, commit)

    def record_ack(self, state, item):
        state.setdefault("acked", []).append(item)

    async def has_pending(self):
        state = await self.state()
        return bool(state.get("ready"))

    @staticmethod
    def now():
        return datetime.now(UTC).isoformat()
