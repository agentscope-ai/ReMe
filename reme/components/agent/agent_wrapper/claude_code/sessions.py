"""Claude session locations and per-session writer locks."""

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .....utils.concurrency import complete_in_thread
from .....utils.workspace_files import WorkspaceFiles
from ..file_sessions import FileSessions
from .session_store import read_entries


class SessionData(BaseModel, extra="forbid", frozen=True):
    """Only the native session location belongs to ReMe."""

    cwd: str
    config_dir: str


class CcSessions(FileSessions):
    """Serialize native mutations while allowing lock-free reads of atomic metadata."""

    def __init__(self, root: Path, workspace: Path) -> None:
        super().__init__(WorkspaceFiles(root))
        self.workspace = workspace

    def path(self, session_id: str) -> Path:
        """Contain ReMe-owned metadata in the explicitly configured storage directory."""
        session_id = self.validate_id(session_id)
        return self.files.path(f"{session_id}.json")

    @staticmethod
    def location(options: Any) -> SessionData:
        """Match the effective subprocess cwd and CLAUDE_CONFIG_DIR without global env changes."""
        cwd = Path(options.cwd).resolve()
        config_dir = Path(options.env["CLAUDE_CONFIG_DIR"]).expanduser()
        return SessionData(cwd=str(cwd), config_dir=str((cwd / config_dir).resolve()))

    async def load(self, session_id: str, default: SessionData) -> SessionData:
        """Resolve a session in the configured native storage."""
        path = self.path(session_id)

        def read():
            data = SessionData.model_validate_json(self.files.read(path)) if path.is_file() else default
            config_dir = Path(data.config_dir).resolve()
            if config_dir != Path(default.config_dir).resolve() and not config_dir.is_relative_to(
                self.workspace.resolve(),
            ):
                raise ValueError("Claude session config directory is outside its configured location")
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

    async def entries(self, session_id: str, data: SessionData, store: Any = None) -> list[dict] | None:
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

    async def latest(self, data: SessionData, store: Any = None) -> str | None:
        """Resolve native --continue to a main session before taking its writer lease."""
        from claude_agent_sdk import project_key_for_directory

        from .session_store import CcFileSessionStore

        listing_store = store if store is not None else CcFileSessionStore(Path(data.config_dir) / "projects")
        sessions = await listing_store.list_sessions(project_key_for_directory(data.cwd))
        for candidate in sorted(sessions, key=lambda item: item["mtime"], reverse=True):
            try:
                session_id = self.validate_id(candidate["session_id"])
            except ValueError:
                continue
            entries = await self.entries(session_id, data, store)
            if entries and not entries[0].get("isSidechain"):
                return session_id
        return None
