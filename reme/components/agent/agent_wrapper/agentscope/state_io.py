"""Atomic SDK snapshots referencing committed prefixes of append-only display history."""

import asyncio
import json
import os
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from agentscope.state import AgentState

from .....schema.agent_session import SessionMessage
from .....utils.concurrency import complete_in_thread
from .....utils.workspace_files import sync_directory, sync_file


@dataclass
class AsSessionData:
    """Native model state and the history that must survive its compression."""

    state: AgentState
    messages: list[SessionMessage] = field(default_factory=list)
    last_turn_id: str | None = None
    history_path: Path | None = field(default=None, repr=False)
    saved_messages: list[SessionMessage] = field(default_factory=list, repr=False)


class AsStateHandler:
    """Serialize / deserialize AgentState to a JSONL file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @classmethod
    def for_session(cls, directory: str | Path, session_id: str) -> "AsStateHandler":
        """Create a handler for ``<directory>/<session_id>.jsonl``."""
        if not session_id or session_id in {".", ".."} or Path(session_id).name != session_id:
            raise ValueError(f"Invalid session_id: {session_id!r}")
        path = Path(directory) / session_id / "state.json"
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError("AgentScope session path cannot be a symlink")
        return cls(path)

    def exists(self) -> bool:
        """Return whether the state file exists."""
        return self.path.is_file()

    async def dump(self, state: AgentState) -> Path:
        """Write a standalone SDK state without application display history."""
        return await self.dump_session(AsSessionData(state))

    async def dump_session(self, session: AsSessionData) -> Path:
        """Finish serialization, history append and snapshot publication off the event loop."""
        await complete_in_thread(self._dump_session, session)
        return self.path

    def history_path(self) -> Path:
        """Keep paired history under the configured state directory, without symlink redirects."""
        root = self.path.parent.resolve()
        path = root / "history.jsonl"
        if path.parent.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("AgentScope history path escapes its configured storage directory")
        if path.exists() and not path.is_file():
            raise ValueError("AgentScope history must be a regular file")
        return path

    def _dump_session(self, session: AsSessionData) -> None:
        history = self.history_path()
        committed = 0
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open(encoding="utf-8") as stream:
                metadata = json.load(stream)
                committed = self._history_size(metadata)
        start = 0
        if session.history_path == history:
            for previous, current in zip(session.saved_messages, session.messages):
                if previous != current:
                    break
                start += 1
        changed = start != len(session.messages) or start != len(session.saved_messages)
        raw = b""
        if changed or session.history_path != history:
            record = {"start": start, "messages": [m.model_dump(mode="json") for m in session.messages[start:]]}
            raw = (json.dumps(record) + "\n").encode("utf-8")
        content = json.dumps(
            {
                "state": session.state.model_dump(mode="json"),
                "last_turn_id": session.last_turn_id,
                "history_bytes": committed + len(raw),
            },
            ensure_ascii=False,
        )
        history.parent.mkdir(parents=True, exist_ok=True)
        if raw or history.exists():
            with history.open("r+b" if history.exists() else "w+b") as stream:
                if stream.seek(0, os.SEEK_END) < committed:
                    raise ValueError("AgentScope history is shorter than its committed prefix")
                # Only an uncommitted tail can be removed. The old snapshot stays readable on failure.
                stream.truncate(committed)
                stream.seek(committed)
                stream.write(raw)
                stream.flush()
                sync_file(stream.fileno())
            sync_directory(history.parent)
        self._write(content)
        session.history_path = history
        session.saved_messages = [*session.saved_messages[:start], *deepcopy(session.messages[start:])]

    def _write(self, content: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_path, self.path)
            sync_directory(self.path.parent)
        finally:
            tmp_path.unlink(missing_ok=True)

    async def load(self) -> AgentState:
        """Read native state through the same parser used by session operations."""
        return (await self.load_session()).state

    async def load_session(self) -> AsSessionData:
        """Read a complete session; Unicode separators inside JSON strings stay intact."""
        return await asyncio.to_thread(self._load_session)

    @staticmethod
    def _history_size(metadata: dict) -> int:
        size = metadata["history_bytes"]
        if type(size) is not int or size < 0:
            raise ValueError("Invalid AgentScope history prefix")
        return size

    def _load_session(self) -> AsSessionData:
        metadata = json.loads(self.path.read_bytes())
        state = AgentState.model_validate(metadata["state"])
        messages = []
        history = self.history_path()
        remaining = self._history_size(metadata)
        if remaining:
            with history.open("rb") as stream:
                while remaining:
                    line = stream.readline(remaining)
                    if not line.endswith(b"\n"):
                        raise ValueError("Incomplete committed AgentScope history")
                    remaining -= len(line)
                    record = json.loads(line)
                    start = record["start"]
                    if type(start) is not int or not 0 <= start <= len(messages):
                        raise ValueError("Invalid AgentScope history offset")
                    messages[start:] = [SessionMessage.model_validate(item) for item in record["messages"]]
        return AsSessionData(
            state,
            messages,
            metadata.get("last_turn_id"),
            history,
            deepcopy(messages),
        )
