"""Lifecycle, dependencies and visible messages shared by all Harness sources."""

from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, JsonValue, TypeAdapter, field_validator
from pydantic_core import from_json

from reme_app import Ref, Settings
from reme.plugins.context.components.agent.context import ContextAgent
from reme.plugins.context.components.inbox import HarnessInbox
from reme.plugins.context.components.resource_store.harness.store import HarnessStore
from reme.plugins.file_system import CallScope

from ..base import BaseConnector
from .redaction import redact_text


@dataclass(frozen=True)
class InvalidRecord:
    """A bounded source record that cannot be interpreted as an event."""

    reason: str


_SOURCE_JSON = TypeAdapter(JsonValue, config=ConfigDict(allow_inf_nan=False, hide_input_in_errors=True))


def decode_json(data):
    # Validate Unicode and finite numbers before touching parser state. A decimal
    # exponent can overflow even when the source contains no NaN or Infinity.
    return _SOURCE_JSON.validate_python(from_json(data, cache_strings=False))


def decode_event(data):
    try:
        value = decode_json(data)
    except (ValueError, RecursionError):
        return InvalidRecord("invalid JSON")
    return value if isinstance(value, dict) else InvalidRecord("expected a JSON object")


class WatcherSettings(Settings):
    root: Path
    start_at: Literal["beginning", "end"] = "end"
    max_message_chars: int | None = Field(
        default=None,
        gt=0,
        strict=True,
        description="Override the per-message limits of 2,000 characters for users and 1,000 for assistants.",
    )

    @field_validator("root")
    @classmethod
    def absolute_root(cls, path):
        root = path.expanduser()
        if not root.is_absolute():
            raise ValueError("Configure an absolute root")
        return root


class BaseHarnessWatcher(BaseConnector):
    store = Ref(HarnessStore)
    recipients = Ref(ContextAgent, many=True)

    settings_model = WatcherSettings

    def _init(self):
        self.harness = self.backend
        self.root = self.settings.root
        self.max_message_chars = self.settings.max_message_chars
        self.start_at = self.settings.start_at
        self.journal = None

    @property
    def journal_root(self):
        return self.root.resolve()

    def check_source(self):
        """Revalidate a reader bound to a live source before publishing a page."""

    async def _close(self):
        self.journal = None

    @property
    def scope(self):
        paths = [self.store.source_path(self.harness), *(agent.inbox.state_path for agent in self.recipients)]
        return CallScope(paths, paths)

    async def _start(self):
        await super()._start()
        if any(
            not isinstance(agent.inbox, HarnessInbox) or agent.file_system is not self.store.file_system
            for agent in self.recipients
        ):
            raise ValueError("Watchers and recipients must share the configured file system")

    async def collect(self, scope):
        from .journal import Journal

        for grant in self.scope.write_paths:
            scope.require(grant.path, write=True)
        async with self.store.file_system.guard_resources():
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

    def parser_state(self, batch, progress):
        """Resume a committed parser or initialize it for history verification."""
        return progress.setdefault("parser", {"session_id": batch.session_id})

    def parse_record(self, record, state):
        """Never let an answer bridge a gap in the source conversation."""
        row = record if isinstance(record, InvalidRecord) else self.parse(record, state)
        if not isinstance(row, InvalidRecord):
            return row
        # Drop open questions and response fragments but retain session metadata.
        self.interrupt_turn(state)
        return row

    def interrupt_turn(self, state):
        for key in state.keys() - {"session_id", "cwd", "ignore"}:
            del state[key]

    @abstractmethod
    def parse(self, record, state):
        """Return a visible message, None for an ignored event, or InvalidRecord."""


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
    if not state.get("turn_id") or role == "assistant" and not state.get("active"):
        return None
    # An explicit stop closes the turn even when no visible blocks survive.
    if phase == "final_answer":
        state["active"] = False
    if not parts:
        return None
    if role == "user":
        state.update(active=True, working_directory=state.get("cwd"))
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
    return row
