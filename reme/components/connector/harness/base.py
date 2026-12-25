"""Lifecycle, dependencies and visible messages shared by all Harness sources."""

import asyncio
from abc import ABC, abstractmethod
from pathlib import Path

from ....core.component import BaseComponent
from ....enumeration import ComponentEnum
from ...file_system import FileSystem
from .redaction import redact_text


class BaseHarnessAgentWatcher(BaseComponent, ABC):
    component_type = ComponentEnum.CONNECTOR
    rebuild_on_dependency_change = True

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
        self._poll_lock = asyncio.Lock()
        self.journal = None

    @property
    def recipients(self):
        return [getattr(self, key) for key in self._recipients]

    async def _close(self):
        self.journal = None

    async def watch(self, scope):
        from .journal import Journal

        async with self._poll_lock:
            try:
                if self.journal is None:
                    self.journal = Journal(self)
                    await self.journal.restore(scope)
                    await self._restore(scope)
                result = await self._poll(scope)
                await self.journal.finish_baseline(scope)
                return result
            except BaseException:
                # Restore only durable progress after an interrupted poll.
                await self._close()
                raise

    @abstractmethod
    async def _restore(self, scope):
        """Resume committed sessions or capture the initial end of each source."""

    @abstractmethod
    async def _poll(self, scope):
        """Read one bounded batch and acknowledge only committed sessions."""

    @abstractmethod
    def parse(self, record, state):
        """Normalize a native event into one visible message or None."""


def blocks(raw):
    """Only inspect top-level blocks. Nested tool results are not user input."""
    if isinstance(raw, str):
        return [{"type": "text", "text": raw}]
    if isinstance(raw, dict):
        return [raw]
    return [part for part in raw if isinstance(part, dict)] if isinstance(raw, list) else []


def image_data(part):
    source = part.get("source")
    if isinstance(source, dict) and source.get("type") == "base64":
        data = source.get("data")
    else:
        data = part.get("data") or part.get("image_url") or part.get("url")
        if isinstance(data, dict):
            data = data.get("url")
    if not isinstance(data, str):
        return ""
    if data.startswith("data:image/"):
        return data.partition(";base64,")[2]
    # Never resolve external URLs or read local files.
    return "" if ":" in data else data


def content(parts):
    result = []
    for part in blocks(parts):
        kind = str(part.get("type")).lower()
        text = part.get("text")
        if kind in {"text", "input_text", "output_text"} and isinstance(text, str) and text:
            result.append({"type": "text", "text": redact_text(text)})
        elif kind in {"image", "input_image", "local_image", "localimage", "image_url"}:
            result.append({"type": "data", "data": image_data(part)})
        elif kind in {"audio", "input_audio", "local_audio", "localaudio", "video", "document", "input_file"}:
            result.append({"type": "data", "kind": kind, "missing": True})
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
