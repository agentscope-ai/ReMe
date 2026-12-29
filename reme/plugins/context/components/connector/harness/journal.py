"""Keep the parser and durable read position isolated for each source."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.components.resource_store.base import check_writes
from reme.plugins.context.components.resource_store.harness.transcript import decode_cursor, encode
from reme.plugins.context.schema.session import Session
from reme.plugins.file_system.runtime.records import existing, record_capacity, save
from reme.plugins.file_system.schema import WriteCondition

from .base import InvalidRecord


class InvalidTail(ValueError):
    """Only the final record failed to parse. No writes have taken place."""


@dataclass(frozen=True)
class SessionBatch:
    """One ordered slice of a session. Only the source interprets its cursor."""

    session_id: str
    path: str
    previous: dict | None
    cursor: dict
    records: Iterable[tuple[int, dict | InvalidRecord | None]]
    tail: int
    boundary: int = -1
    reset: bool = False

    def reset_state(self, progress):
        progress.clear()

    def accept(self, progress, row, historical):
        return True

    def close_turn(self, progress, turn_id):
        """Record a turn boundary even when the parser emits no reply."""

    async def prepare(self, watcher, messages, *, progress=None):
        """Materialize any deferred input before publishing the session."""


class Journal:
    def __init__(self, watcher):
        self.watcher = watcher
        self.store = watcher.store
        self.fs = self.store.file_system
        self.root = str(watcher.journal_root)
        self.resource = self.store.resource
        self.folder = self.resource.child(watcher.harness)
        self.paths = {}
        self.cursors = {}
        self.baseline_path = self.folder.child("baseline.json")
        self.baseline = {}
        self.waiting_since_ns = None
        self.baseline_token = None
        self._saved_sources = 0
        self._pages = {}

    @property
    def needs_baseline(self):
        return self.watcher.start_at == "end" and self.baseline_token is None

    async def restore(self, scope):
        async with self.fs.files(scope=scope) as files:
            await files.mkdir(self.folder, parents=True)
            baseline = await existing(files, self.baseline_path)
        async for session, record, _ in self.store.checkpoints(scope, self.watcher.harness):
            if record["root"] != self.root:
                raise ValueError("Session cursor belongs to another root")
            self.paths[session.session_id] = record["path"]
            self.cursors[session.session_id] = record["cursor"]
        if baseline:
            checkpoint = json.loads(baseline.data)
            previous_count = 0
            while "pages" in checkpoint:
                digests = checkpoint["pages"]
                if not isinstance(digests, list) or len(digests) <= previous_count:
                    raise ValueError("Invalid baseline page index")
                previous_count = len(digests)
                data = bytearray()
                for digest in digests:
                    path = self.folder.child(f"baseline-{digest}.bin")
                    async with self.fs.files(scope=scope) as files:
                        page = await files.read_blob(path)
                    if sha256(page.data).hexdigest() != digest:
                        raise ValueError("Invalid baseline page")
                    self._pages[path] = page.change_token
                    data.extend(page.data)
                checkpoint = json.loads(data)
            if checkpoint["root"] != self.root:
                raise ValueError("Session baseline belongs to another root")
            self.baseline_token = baseline.change_token
            self.baseline = checkpoint["sources"]
            self.waiting_since_ns = checkpoint["waiting_since_ns"]
            self._saved_sources = len(self.baseline)

    async def save_baseline(self, scope, sources, *, waiting_since_ns=None):
        # Even an empty first scan has a boundary. Save it before any delivery.
        data = encode({"root": self.root, "sources": sources, "waiting_since_ns": waiting_since_ns})
        # Each page and the root get a fresh budget, including any remote verification reads.
        size = record_capacity(self.fs, shared_budget=False)
        if not size:
            raise FileSystemError("limit_exceeded", "max_total_read_bytes exceeded")
        pages = {}
        # Each index must fit fewer pages than the level it describes. Only
        # publish the root once all referenced pages, including indexes, exist.
        while len(data) > size:
            offsets = range(0, len(data), size)
            digests = [sha256(data[offset : offset + size]).hexdigest() for offset in offsets]
            index = encode({"pages": digests})
            if len(index) > (len(digests) - 1) * size:
                raise ValueError("File limit too small for a baseline page index")
            for offset, digest in zip(offsets, digests, strict=True):
                chunk = data[offset : offset + size]
                path = self.folder.child(f"baseline-{digest}.bin")
                async with self.fs.files(scope=scope) as files:
                    previous = await existing(files, path)
                    if previous and previous.data != chunk:
                        raise ValueError("Conflicting baseline page")
                    pages[path] = await save(files, path, chunk, previous)
            data = index
        async with self.fs.files(scope=scope) as files:
            token = self.baseline_token
            condition = WriteCondition.match(token) if token else WriteCondition("missing")
            self.baseline_token = (await files.write_bytes(self.baseline_path, data, condition=condition)).change_token
        self.baseline = sources
        self._saved_sources = len(sources)
        self.waiting_since_ns = waiting_since_ns
        retired, self._pages = self._pages, pages
        for path in retired.keys() - pages.keys():
            async with self.fs.files(scope=scope) as files:
                await files.unlink(path, expected_token=retired[path])

    async def finish_baseline(self, scope):
        # Even when the final session has finished, the source remains initialized.
        if len(self.baseline) != self._saved_sources:
            await self.save_baseline(scope, self.baseline)

    def _parse(self, batch, progress):
        # Parser state belongs to the committed cursor. A failed delivery always
        # replays the same input, even if the transcript write already succeeded.
        if batch.reset:
            batch.reset_state(progress)
        state = progress.setdefault("parser", {"session_id": batch.session_id})
        messages = progress.pop("pending", [])
        boundary = progress.pop("boundary", batch.boundary)
        position = None
        skipped = 0
        first_error = None
        for position, record in batch.records:
            active_turn = state.get("turn_id") if state.get("active") else None
            row = self.watcher.parse_record(record, state)
            if isinstance(row, InvalidRecord):
                # Give the producer a chance to repair the last event in place.
                if position == batch.tail:
                    raise InvalidTail(f"{row.reason} at position {position}")
                if not skipped:
                    first_error = f"{position} ({row.reason})"
                skipped += 1
                row = None
            if state["session_id"] != batch.session_id:
                raise ValueError("Session changed inside one batch")
            if row and batch.accept(progress, row, position <= boundary):
                messages.append(row)
            if row and row["role"] == "assistant" and row.get("phase") == "final_answer":
                batch.close_turn(progress, row["turn_id"])
            elif active_turn and not state.get("active"):
                batch.close_turn(progress, active_turn)
            if position <= boundary:
                # Carry only turns still open at the initial end of history.
                if "open_turns" in state:
                    # Claude can close one overlapping request without a visible reply.
                    messages = [m for m in messages if m["turn_id"] in state["open_turns"]]
                elif not state.get("active"):
                    messages.clear()
                elif row and row.get("phase") == "final_answer":
                    messages = [m for m in messages if m["turn_id"] != row["turn_id"]]
        if position is None:
            raise ValueError("Expected a nonempty session batch")
        if position < boundary:
            progress.update(pending=messages, boundary=boundary)
            messages = []
        return messages, skipped, first_error

    async def _deliver(self, source, messages):
        completed = {r["turn_id"] for r in messages if r.get("phase") == "final_answer"}
        for turn in source.turns_by_start.values():
            if turn["turn_id"] not in completed:
                continue
            ref = {"harness": source.session.harness, "session_id": source.session.session_id, "ranges": turn["ranges"]}
            for agent in self.watcher.recipients:
                await agent.inbox.put(ref, generation=turn["generation"], source=source)

    async def commit(self, scope, batch: SessionBatch):
        session = Session(self.watcher.harness, batch.session_id)
        cursor_path = session.path(self.resource, "cursor.json")
        meta_path = session.path(self.resource, "meta.json")
        async with self.fs.files(scope=scope) as files:
            previous = await existing(files, cursor_path)
            old = await existing(files, meta_path)
            meta = json.loads(old.data) if old else {}
            if old and (not isinstance(meta, dict) or not meta.get("cursor")):
                raise ValueError("Invalid session ownership record")
            progress = decode_cursor(previous, session) if previous else {}
            for record in (meta, progress):
                if record and (record["root"], record["path"]) != (self.root, batch.path):
                    raise ValueError("Conflicting session owner")
            if progress.get("cursor") != batch.previous:
                raise ValueError("Session cursor moved")
            if meta.get("retired_token"):
                # Cleanup must finish retiring the previous generation before a new append.
                raise ValueError("Session retirement is incomplete")
            if old and not previous and meta.get("pending_first") is not True:
                raise ValueError("Missing cursor for an existing session")
            if batch.reset and progress.get("pending"):
                # Check any open questions against the replacement before discarding their references.
                await batch.prepare(self.watcher, progress["pending"])
            messages, skipped, first_error = self._parse(batch, progress)
            await batch.prepare(self.watcher, messages, progress=progress)
            self.watcher.check_source()
            await files.mkdir(cursor_path.parent, parents=True)
            progress.update(root=self.root, path=batch.path, cursor=batch.cursor)
            check_writes(files, len(encode(progress)))
            if not previous:
                # The first delivery may be interrupted before it can publish a cursor.
                meta["pending_first"] = True
            else:
                meta.pop("pending_first", None)
            meta.update(root=self.root, path=batch.path, cursor=batch.cursor)
            if messages:
                source, old = await self.store.append(
                    files, session, meta, messages, self.watcher.max_message_chars, old=old
                )
            elif meta.get("creation") and not meta.get("change_token"):
                raise ValueError("Expected the uncommitted session input")
            if previous:
                meta.pop("creation", None)
            meta_token = await save(files, meta_path, meta, old)

        if messages:
            await self._deliver(source, messages)
        async with self.fs.files(scope=scope) as files:
            try:
                await save(files, cursor_path, progress, previous)
            except FileSystemError:
                if json.loads(await files.collect(cursor_path)) != progress:
                    raise
            self.paths[session.session_id] = batch.path
            self.cursors[session.session_id] = batch.cursor
            if skipped:
                self.watcher.logger.warning(
                    f"Skipped {skipped} invalid record(s) in {session.key} starting at {first_error}"
                )
            if not previous:
                meta.pop("pending_first")
                meta.pop("creation", None)
                await files.write_bytes(meta_path, encode(meta), condition=WriteCondition.match(meta_token))
