"""File-backed session store for the Claude Agent SDK."""

import asyncio
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from ....schema.agent_session import SessionHistoryUnavailable
from ....utils.files.file_sync import sync_directory, sync_file

if TYPE_CHECKING:
    from claude_agent_sdk import SessionKey, SessionListSubkeysKey, SessionStoreEntry, SessionStoreListEntry


def read_entries(path: Path, session_id: str, *, allow_partial=False) -> list[dict]:
    """An incomplete native write can end in the middle of a UTF-8 character."""
    entries = []
    with path.open("rb") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if allow_partial and not line.endswith(b"\n"):
                    break
                raise SessionHistoryUnavailable(session_id, f"Unreadable Claude history at line {number}") from exc
            if not isinstance(entry, dict):
                raise SessionHistoryUnavailable(session_id, f"Invalid Claude transcript entry at line {number}")
            entries.append(entry)
    return entries


class CcFileSessionStore:
    """Persist SDK session entries as JSONL under ``project_key/session_id``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def _safe_parts(value: str) -> list[str]:
        parts = [part for part in value.split("/") if part]
        if not parts or any(part in {".", ".."} for part in parts):
            raise ValueError(f"Invalid session store path component: {value!r}")
        return parts

    def _path(self, *values: str) -> Path:
        path = self.root.joinpath(*(part for value in values for part in self._safe_parts(value)))
        resolved_root = self.root.resolve()
        resolved_path = path.resolve()
        if resolved_root != resolved_path and resolved_root not in resolved_path.parents:
            raise ValueError(f"Session store path escapes root: {resolved_path}")
        return path

    def _project_dir(self, project_key: str) -> Path:
        return self._path(project_key)

    def _path_for_key(self, key: "SessionKey") -> Path:
        values = [key["project_key"], key["session_id"]]
        if subpath := key.get("subpath"):
            values.append(subpath)
        target = self._path(*values)
        path = target.with_name(target.name + ".jsonl")
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError(f"Session store path escapes root: {path}")
        return path

    async def append(self, key: "SessionKey", entries: list["SessionStoreEntry"]) -> None:
        """Append entries while treating their UUIDs as idempotency keys."""
        if not entries:
            return

        path = self._path_for_key(key)
        existing = read_entries(path, key["session_id"]) if path.exists() else []
        seen = {entry.get("uuid") for entry in existing if entry.get("uuid")}
        # Encode the whole batch before touching the file. A bad later entry
        # must not leave earlier UUIDs committed on a failed append.
        new_lines = []
        for entry in entries:
            uuid = entry.get("uuid")
            if uuid and uuid in seen:
                continue
            if uuid:
                seen.add(uuid)
            new_lines.append(json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
        if not new_lines:
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as file:
            if file.tell():
                file.seek(-1, 2)
                if file.read(1) != b"\n":
                    file.write(b"\n")
            file.writelines(new_lines)
            file.flush()
            sync_file(file.fileno())
        sync_directory(path.parent)

    async def load(self, key: "SessionKey") -> list["SessionStoreEntry"] | None:
        """Load all entries for a session or subkey."""

        def read():
            path = self._path_for_key(key)
            return read_entries(path, key["session_id"], allow_partial=True) if path.is_file() else None

        return await asyncio.to_thread(read)

    async def list_sessions(self, project_key: str) -> list["SessionStoreListEntry"]:
        """List main sessions stored under a project key."""
        project_dir = self._project_dir(project_key)
        if not project_dir.is_dir():
            return []
        return [
            {"session_id": path.stem, "mtime": int(path.stat().st_mtime * 1000)}
            for path in project_dir.glob("*.jsonl")
            if path.is_file()
        ]

    async def delete(self, key: "SessionKey") -> None:
        """Delete one subkey, or a main session and all of its subkeys."""
        path = self._path_for_key(key)
        if path.exists():
            path.unlink()

        if not key.get("subpath"):
            session_dir = self._path(key["project_key"], key["session_id"])
            if session_dir.exists():
                shutil.rmtree(session_dir)

    async def list_subkeys(self, key: "SessionListSubkeysKey") -> list[str]:
        """List subpaths stored below a main session."""
        session_dir = self._path(key["project_key"], key["session_id"])
        if not session_dir.is_dir():
            return []
        return [
            path.relative_to(session_dir).with_suffix("").as_posix()
            for path in session_dir.rglob("*.jsonl")
            if path.is_file()
        ]
