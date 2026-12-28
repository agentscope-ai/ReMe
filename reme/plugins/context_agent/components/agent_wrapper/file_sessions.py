"""UUIDs and writer locks for file-backed agent sessions."""

import asyncio
import re
from uuid import uuid4
from weakref import WeakValueDictionary

from reme.plugins.context_agent.sessions.workspace_files import WorkspaceFiles

_UUID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.IGNORECASE)


class FileSessions:
    """Serialize writes to each target while allowing a fork to read its source."""

    def __init__(self, files: WorkspaceFiles):
        self.files = files
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    @staticmethod
    def validate_id(value: str) -> str:
        if not isinstance(value, str) or not _UUID.fullmatch(value):
            raise ValueError(f"session_id must be a valid UUID: {value!r}")
        return value.lower()

    @classmethod
    def resolve(cls, *, resume=None, session_id=None, fork_session=False) -> tuple[str | None, str]:
        """An explicit ID creates a new session. Only resume can reuse a session."""
        source = cls.validate_id(resume) if resume is not None else None
        if fork_session and source is None:
            raise ValueError("fork_session=True requires resume")
        if source and not fork_session:
            if session_id is not None:
                raise ValueError("session_id cannot be used with resume unless fork_session=True")
            return source, source
        target = cls.validate_id(session_id) if session_id is not None else str(uuid4())
        if source == target:
            raise ValueError("A fork must have a different session_id")
        return source, target

    def lease(self, session_id: str) -> asyncio.Lock:
        return self._locks.setdefault(self.validate_id(session_id), asyncio.Lock())

    def in_use(self, session_id: str) -> bool:
        """Include queued writers. The last writer releases the final reference to its lock."""
        return session_id in self._locks
