"""One Runtime's durable native-session references."""

import asyncio
from collections import deque

from ....schema.proactive_runtime import AgentSession
from ....utils.async_utils import complete_in_thread, finish_cleanup


class RuntimeSessions:
    """Keep the ordered journal of primary native sessions."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.lock = asyncio.Lock()
        self.active_session_id = None

    @property
    def path(self):
        """Locate this Runtime's native-session reference journal."""
        return self.runtime.files.checked(self.runtime.directory / "sessions.jsonl")

    def _records(self):
        for value in self.runtime.files.iter_jsonl(self.path, incomplete_ok=True):
            if not value.get("temporary"):
                yield AgentSession.model_validate(value)

    async def current(self):
        """Select the newest nontemporary native-session reference."""

        def latest():
            records = deque(self._records(), maxlen=1)
            return records.pop() if records else None

        current = await asyncio.to_thread(latest)
        self.active_session_id = current.session_id if current else None
        return current

    async def list(self, offset=0, limit=10):
        """Page persisted references without opening a native session."""
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid session pagination")

        def read():
            """Return an isolated read-only projection."""
            records = deque(maxlen=offset + limit)
            total = 0
            for record in self._records():
                records.append(record)
                total += 1
            return {
                "items": [
                    record.model_dump(mode="json") for record in list(reversed(records))[offset : offset + limit]
                ],
                "total": total,
                "offset": offset,
                "limit": limit,
            }

        return await asyncio.to_thread(read)

    async def ensure(self, options, *, new=False):
        """Continue the current conversation or explicitly start a new one."""
        wrapper = self.runtime.agent_wrapper
        previous = await self.current()
        if not new and previous is not None:
            return previous.session_id

        if options is None:
            options = await complete_in_thread(self.runtime.session_options)
        identifier = await wrapper.create_session(**options)
        try:
            record = AgentSession(session_id=identifier, created_at=self.runtime.now())
            await complete_in_thread(self.runtime.files.append_jsonl, self.path, record.model_dump(mode="json"))
        except BaseException:
            await finish_cleanup(wrapper.release_session(identifier))
            raise
        self.active_session_id = identifier
        self.runtime.live_turns.clear()
        if previous is not None:
            try:
                await wrapper.release_session(previous.session_id)
            except Exception as exc:
                self.runtime.logger.warning(f"Could not release previous session: {exc}")
        return identifier
