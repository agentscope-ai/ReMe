"""Idempotent event intake with a recoverable per-message journal."""

import asyncio
from uuid import uuid4

from ...core.registry import R
from ..connector import FetchRequest
from .batch import BatchInbox


@R.register("message")
class MessageInbox(BatchInbox):
    async def _start(self):
        await super()._start()
        for event in sorted(await self.records("m_"), key=lambda row: row["received_at"]):
            await self._enqueue(event["message_id"])

    async def _enqueue(self, key):
        def add(state):
            if key not in state.get("acked", ()) and key not in state.get("ready", ()):
                state.setdefault("ready", []).append(key)
                return True
            return False

        if await self.update(self.state_path, add):
            self.wake()

    async def put(self, message, *, source, dedup_key):
        if not isinstance(message, dict):
            raise ValueError("Expected an event object")
        key = self.key("m_", source, dedup_key)
        async with self.control.lock:
            if not self.control.enabled:
                return None
            await self.update_record(
                key,
                lambda row: row
                or row.update(
                    message_id=key, source=source, dedup_key=dedup_key, received_at=self.now(), message=message
                ),
            )
            await self._enqueue(key)
        return key

    async def collect(self, connector, *, page_size=None):
        """Commit a small page and its cursor in one write. Never overwrite unread events."""
        if page_size is None:
            page_size = 20
        source = connector.name
        if type(page_size) is not int or page_size < 1:
            raise ValueError("Invalid batch size")
        state = await self.state()
        if not self.control.enabled or source in state.get("pages", {}):
            return 0
        cursor = state.get("cursors", {}).get(source)
        async with asyncio.timeout(60):
            page = await connector.fetch(FetchRequest(cursor, page_size))
        if page is None:
            return 0
        if not isinstance(page.next_cursor, dict) or page.next_cursor == cursor or len(page.items) > page_size:
            raise ValueError("Message page must fit the batch and advance the cursor")
        messages = page.items
        if not all(isinstance(item, dict) for item in messages):
            raise ValueError("Expected messages")
        ref = {"source": source, "id": uuid4().hex}

        def commit(state):
            cursors = state.setdefault("cursors", {})
            if cursors.get(source) != cursor:
                return False
            cursors[source] = page.next_cursor
            if messages:
                state.setdefault("pages", {})[source] = messages
                state.setdefault("ready", []).append(ref)
            return True

        async with self.control.lock:
            if not self.control.enabled or not await self.update(self.state_path, commit):
                return 0
        if messages:
            self.wake()
        return len(messages)

    def record_ack(self, state, item):
        if isinstance(item, dict):
            del state["pages"][item["source"]]
        else:
            super().record_ack(state, item)

    def select(self, state, match_project):
        return state.get("ready", [])[:1]

    async def read_items(self, refs):
        if refs and isinstance(refs[0], dict):
            state = await self.state()
            if refs[0] not in state["ready"]:
                raise ValueError("Message page has already been released")
            return state["pages"][refs[0]["source"]]
        return [await self.update_record(key, lambda row: row["message"]) for key in refs]
