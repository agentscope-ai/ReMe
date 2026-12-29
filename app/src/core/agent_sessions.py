"""Resolve SDK storage and bind session IDs to an application workspace and caller."""

import asyncio
import json
import re
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from weakref import WeakValueDictionary

from ..utils.concurrency import complete_in_thread
from ..utils.workspace_files import WorkspaceFiles
from .access import Caller, check_application, current_caller


def agent_root(component) -> Path:
    """Resolve the native SDK directory for a hosted or standalone component."""
    workspace = component.app.config.workspace if component.app is not None else None
    return component.paths.workspace / getattr(workspace, "agent_dir", "agents")


class SessionOwner:
    """Use an immutable sidecar without changing provider-owned session formats."""

    def __init__(self, component):
        check_application(component.app)
        caller = current_caller.get() or getattr(component.app, "scope", Caller())
        paths = component.paths
        identity = [paths.app_name, str(paths.workspace), caller.subject]
        self.key = sha256(json.dumps(identity).encode()).hexdigest()
        self.files = WorkspaceFiles(component.session_path)

    def path(self, session_id):
        return self.files.path(f".owners/{sha256(session_id.encode()).hexdigest()}")

    async def check(self, session_id, *, create=False):
        """Only a newly allocated session may establish ownership, including after restart."""

        def verify():
            path = self.path(session_id)
            if create:
                self.files.write(path, self.key, create_only=True)
            try:
                saved = self.files.read(path)
            except FileNotFoundError:
                saved = None
            if saved != self.key:
                raise PermissionError("Agent session is not owned by this caller")

        await complete_in_thread(verify)


_UUID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.IGNORECASE)


class FileSessions:
    """Serialize writes to each target while allowing a fork to read its source."""

    def __init__(self, files: WorkspaceFiles):
        self.files = files
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    @staticmethod
    def directory(root: Path, sdk: str, name: str) -> Path:
        """Keep wrapper names distinct even on case-insensitive filesystems."""
        key = sha256(name.encode()).hexdigest()
        return WorkspaceFiles(root).path(f"{sdk}/{key}")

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
