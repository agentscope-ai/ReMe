"""One Rust JSONL reader per configured Harness root."""

import asyncio
from abc import ABC, abstractmethod
from pathlib import Path

from ....core.component import BaseComponent
from ....enumeration import ComponentEnum
from ...file_system import FileSystem
from .redaction import redact_text


class BaseHarnessAgentWatcher(BaseComponent, ABC):
    component_type = ComponentEnum.CONNECTOR

    def __init__(
        self,
        *,
        root,
        agent_names,
        start_at="end",
        file_system="default",
        max_message_chars=1000,
        **kwargs,
    ):
        from ...inbox import HarnessInbox

        super().__init__(**kwargs)
        self.root = Path(root).expanduser()
        if not self.root.is_absolute() or start_at not in ("beginning", "end"):
            raise ValueError("Configure an absolute root and a valid start_at")
        if not isinstance(agent_names, list) or not all(isinstance(n, str) and n for n in agent_names):
            raise ValueError("Expected configured recipient names")
        if type(max_message_chars) is not int or max_message_chars < 1:
            raise ValueError("max_message_chars must be a positive integer")
        self.max_message_chars = max_message_chars
        self.start_at = start_at
        self.file_system = self.bind(file_system, FileSystem, optional=False)
        self._recipients = []
        for name in dict.fromkeys(agent_names):
            key = f"_recipient_{len(self._recipients)}"
            setattr(self, key, self.bind(name, HarnessInbox, optional=False))
            self._recipients.append(key)
        self._reader = None
        self._poll_lock = asyncio.Lock()

    async def _start(self):
        import reme_engine

        if "file_watching" not in reme_engine.engine_info().supported_features or not hasattr(
            reme_engine.RemeJsonlWatcher, "restore_files"
        ):
            raise RuntimeError("Install the matching reme-engine with file watching support")

    async def _close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    async def _read_native(self, operation):
        task = asyncio.create_task(asyncio.to_thread(operation))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self._reader.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    @property
    def recipients(self):
        return [getattr(self, key) for key in self._recipients]

    async def watch(self, scope):
        from .journal import Journal

        async with self._poll_lock:
            if not self.root.exists():
                return {"files": 0, "failed_files": 0}
            try:
                if self._reader is None:
                    self._reader = self.open_reader()
                    self._journal = Journal(self)
                    await self._journal.restore(scope)
                return await self._journal.poll(scope)
            except BaseException:
                # An interrupted batch must restart from the durable per-file cursors.
                await self._close()
                raise

    def open_reader(self):
        from reme_engine import RemeJsonlWatcher

        return RemeJsonlWatcher(self.root, pattern=self.pattern)

    @abstractmethod
    def parse(self, record, state):
        """Normalize a native event into one visible message or None."""


def content(parts):
    if isinstance(parts, str):
        parts = [{"type": "text", "text": parts}]
    result = []
    for part in parts:
        kind = part.get("type", "").lower()
        if kind in {"text", "input_text", "output_text"} and part.get("text"):
            result.append({"type": "text", "text": redact_text(part["text"])})
        elif kind in {"image", "input_image", "local_image"}:
            source = part.get("source") or {}
            data = source.get("data") if source.get("type") == "base64" else part.get("image_url", "")
            result.append({"type": "data", "media_type": source.get("media_type"), "data": data})
    return result


def message(state, role, parts, when, *, phase=None, identity=None):
    if not parts or not state.get("turn_id"):
        return None
    if role == "user":
        state.update(active=True, working_directory=state.get("cwd"))
    elif not state.get("active"):
        return None
    state["sequence"] = state.get("sequence", 0) + 1
    row = {
        "session_id": state["session_id"],
        "turn_id": state["turn_id"],
        "message_id": identity or f"{state['turn_id']}:{state['sequence']}",
        "working_directory": state.get("working_directory"),
        "timestamp": when,
        "role": role,
        "content": parts,
    }
    if phase:
        row["phase"] = phase
    if phase == "final_answer":
        state["active"] = False
    return row
