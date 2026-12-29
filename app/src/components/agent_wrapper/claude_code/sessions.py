"""Claude session locations and per-session writer locks."""

import asyncio
import json
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from pydantic import BaseModel

from ....core.agent_sessions import FileSessions, SessionOwner
from ....utils.concurrency import complete_in_thread
from ....utils.workspace_files import WorkspaceFiles
from .session_store import read_entries

if TYPE_CHECKING:
    from claude_agent_sdk import SessionStoreEntry


class SessionData(BaseModel, extra="forbid", frozen=True):
    """Native session location saved by the creating wrapper."""

    cwd: str
    config_dir: str


class CcSessions(FileSessions):
    """Serialize native mutations while allowing lock-free reads of atomic metadata."""

    # Only in-flight writers share locks. Session data belongs to each wrapper.
    _writers: WeakValueDictionary = WeakValueDictionary()

    def __init__(self, root: Path) -> None:
        super().__init__(WorkspaceFiles(root))

    def path(self, session_id: str) -> Path:
        return self.files.path(f"claude_sessions/{self.validate_id(session_id)}.json")

    @asynccontextmanager
    async def write_target(self, session_id: str, data: SessionData, store: Any, *, create: bool):
        """Protect the native file and optional mirror through SDK shutdown."""
        from claude_agent_sdk import project_key_for_directory

        key = (asyncio.get_running_loop(), project_key_for_directory(data.cwd), session_id)
        local = self._writers.setdefault((*key, data.config_dir), asyncio.Lock())
        # Distinct adapters can refer to one mirror, so use the SDK's project and session keys.
        mirror = self._writers.setdefault(key, asyncio.Lock()) if store is not None else nullcontext()
        async with local, mirror:
            if create and (
                await self.exists(session_id, data)
                or (store is not None and await self.exists(session_id, data, store))
            ):
                raise FileExistsError(f"Claude session already exists: {session_id}")
            yield

    async def load(self, session_id: str, default: SessionData) -> SessionData:
        """Resolve a session in the configured native storage."""
        path = self.path(session_id)

        def read():
            data = SessionData.model_validate_json(self.files.read(path)) if path.is_file() else default
            if data.config_dir != default.config_dir:
                raise ValueError("Claude session belongs to a different config directory")
            return data

        return await asyncio.to_thread(read)

    async def save(self, session_id: str, data: SessionData) -> None:
        """Finish one atomic metadata replacement before allowing another session writer."""
        await complete_in_thread(self.files.write, self.path(session_id), data.model_dump_json())

    @staticmethod
    def native_path(session_id: str, data: SessionData) -> Path:
        """Use the SDK's canonical project key and reject escaping transcript symlinks."""
        from claude_agent_sdk import project_key_for_directory

        root = Path(data.config_dir).expanduser().resolve()
        path = root / "projects" / project_key_for_directory(data.cwd) / f"{session_id}.jsonl"
        if not path.resolve().is_relative_to(root):
            raise ValueError("Claude transcript escapes its configured config directory")
        return path

    async def entries(self, session_id: str, data: SessionData, store: Any = None) -> list["SessionStoreEntry"] | None:
        """Read the complete raw history; tolerate only an unfinished final JSONL record."""
        self.validate_id(session_id)
        if store is not None:
            from claude_agent_sdk import project_key_for_directory

            try:
                return await store.load({"project_key": project_key_for_directory(data.cwd), "session_id": session_id})
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"Unreadable Claude session: {session_id}") from exc

        def read():
            path = self.native_path(session_id, data)
            return read_entries(path, session_id, allow_partial=True) if path.is_file() else None

        return await asyncio.to_thread(read)

    async def exists(self, session_id: str, data: SessionData, store: Any = None) -> bool:
        """Keep local existence/status probes independent of transcript size."""
        if store is not None:
            return await self.entries(session_id, data, store) is not None
        return await asyncio.to_thread(lambda: self.native_path(session_id, data).is_file())

    async def latest(self, data: SessionData, store: Any = None, *, owner: SessionOwner) -> str | None:
        """Resolve native --continue to a main session before taking its writer lease."""
        from claude_agent_sdk import project_key_for_directory

        from .session_store import CcFileSessionStore

        listing_store = store if store is not None else CcFileSessionStore(Path(data.config_dir) / "projects")
        sessions = await listing_store.list_sessions(project_key_for_directory(data.cwd))
        for candidate in sorted(sessions, key=lambda item: item["mtime"], reverse=True):
            try:
                session_id = self.validate_id(candidate["session_id"])
                await owner.check(session_id)
            except (ValueError, PermissionError):
                continue
            entries = await self.entries(session_id, data, store)
            if entries and not entries[0].get("isSidechain"):
                return session_id
        return None
