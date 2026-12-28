"""Advance the source cursor and append individual messages in one transaction."""

import asyncio

from reme.app import register

from ...schema.inbox import Delivery
from ...schema.message import FetchRequest
from .batch import BatchInbox


@register("message")
class MessageInbox(BatchInbox):
    async def collect(self, connector, *, page_size=None):
        """Commit a small page and its cursor in one write. Never overwrite unread events."""
        if page_size is None:
            page_size = 20
        source = connector.name
        if type(page_size) is not int or page_size < 1:
            raise ValueError("Invalid batch size")
        state = await self.state()
        if not self.control.enabled:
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

        def commit(state):
            cursors = state.setdefault("cursors", {})
            if cursors.get(source) != cursor:
                return False
            cursors[source] = page.next_cursor
            for message in messages:
                self.enqueue(state, message)
            self.check_capacity(state)
            return True

        async with self.control.lock:
            if not self.control.enabled or not await self.update_state(commit):
                return 0
        if messages:
            self.wake()
        return len(messages)

    async def deliveries(self, refs):
        for ref in refs:
            yield Delivery(ref, [ref["item"]])

    async def read(self, refs):
        if not refs:
            return []
        if not self.matches_selection(await self.state(), refs):
            raise ValueError("Message has changed or already been released")
        return [ref["item"] for ref in refs]
