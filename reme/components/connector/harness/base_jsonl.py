"""Incremental JSONL input. Rust owns file identity, byte offsets and cancellation."""

import asyncio
import json
from io import BytesIO
from pathlib import Path
from time import time_ns

from .base import BaseHarnessAgentWatcher
from .journal import SessionBatch
from .sessions import encode


def records(data, position):
    for line in BytesIO(data):
        position += len(line)
        yield position, json.loads(line)


class BaseJsonlWatcher(BaseHarnessAgentWatcher):
    pattern: str
    _reader = None

    def __init__(self, *, max_record_bytes=20 << 20, **kwargs):
        super().__init__(**kwargs)
        if type(max_record_bytes) is not int or max_record_bytes < 1:
            raise ValueError("max_record_bytes must be a positive integer including the newline")
        self.max_record_bytes = max_record_bytes

    async def _close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        await super()._close()

    async def _read_native(self, operation):
        task = asyncio.create_task(asyncio.to_thread(operation))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self._reader.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    def session_id(self, first, fallback):
        return first.get("sessionId") or fallback

    def open_reader(self):
        from reme_engine import RemeJsonlWatcher

        limits = {"max_record_bytes": self.max_record_bytes, "max_scan_bytes": max(32 << 20, self.max_record_bytes)}
        return RemeJsonlWatcher(self.root, pattern=self.pattern, limits=limits)

    async def _restore(self, scope):
        journal = self.journal
        self.sessions = {path: key for key, path in journal.paths.items()}
        if not self.root.exists():
            if journal.needs_baseline:
                await journal.save_baseline(scope, {}, waiting_since_ns=time_ns())
            return

        self._reader = self.open_reader()
        since = journal.waiting_since_ns
        if journal.needs_baseline or since is not None:
            await self._read_native(self._reader.baseline)
            files = json.loads(self._reader.checkpoint())["files"]
            # An absent root may be a disconnected mount. Keep its old logs behind
            # the history boundary, while collecting files first written after startup.
            created = getattr(self.root.stat(), "st_birthtime", None)
            if since is not None and created is not None and created * 1_000_000_000 <= since:
                since = None
            sources = {
                Path(path).as_posix(): cursor
                for path, cursor in files.items()
                if cursor["offset"] and (since is None or cursor["stamp"]["mtime_ns"] <= since)
            }
            # Replay history to reconstruct turns still open at the boundary.
            self._reader.close()
            self._reader = self.open_reader()
            await journal.save_baseline(scope, sources)
        for path in self.sessions:
            journal.baseline.pop(path, None)
        if self.sessions:
            # The replay boundary belongs to the adapter, not the native reader.
            cursors = {}
            for path, key in self.sessions.items():
                cursor = journal.cursors[key]
                cursors[path] = {field: cursor[field] for field in ("stamp", "offset", "signature")}
            self._reader.restore_files(encode(cursors))

    async def _boundary(self, chunk, initial, stamp):
        if not initial:
            return -1
        boundary = initial["offset"]
        if chunk.start:
            # The first page already verified this boundary. Resume its parser state.
            return boundary
        try:
            if boundary <= chunk.end:
                if json.loads(chunk.cursor_at(boundary))["signature"] == initial["signature"]:
                    return boundary
            elif chunk.stamp.size >= boundary:
                # Check the original offset and signature against the file being read.
                # A copy or a timestamp change alone does not make history new input.
                candidate = encode({**initial, "stamp": stamp})
                await self._read_native(lambda: self._reader.previous_record(chunk.path, candidate))
                return boundary
        except ValueError as exc:
            # Only a stale cursor invalidates history. A read limit must pause this file.
            if str(exc) not in {"file no longer matches the cursor", "offset must end at a complete JSONL record"}:
                raise
        return -1

    def _paused(self, path, reason):
        if "JSONL record exceeds the byte limit" in reason:
            reason += (
                f" ({self.max_record_bytes} bytes including LF). Review the record and restart with a larger "
                f"components.connector.{self.name}.max_record_bytes to resume from the saved position."
            )
        self.logger.warning(f"Paused {path}: {reason}")

    async def _poll(self, scope):
        if not self.root.exists():
            return {"files": 0, "failed_files": 0, "has_more": False, "source_ready": False}
        if self._reader is None:
            await self._restore(scope)
        batch = await self._read_native(self._reader.poll)
        for error in batch.errors:
            self._paused(error.path, error.message)
        failures = len(batch.errors)
        offsets = {}
        files = 0
        for chunk in batch.chunks:
            data = chunk.data
            if not data:
                if not chunk.reset:
                    offsets[chunk.path] = chunk.end
                continue
            path = chunk.path.as_posix()
            try:
                key = self.sessions.get(path)
                if key is None or chunk.reset:
                    first = json.loads(data[: data.index(b"\n")])
                    key = self.session_id(first, key or chunk.path.stem)
                previous = self.journal.cursors.get(key)
                if not chunk.reset and chunk.start != (previous or {}).get("offset", 0):
                    raise ValueError("Unexpected JSONL offset")
                cursor = json.loads(chunk.cursor_at(chunk.end))
                initial = self.journal.baseline.get(path)
                if previous:
                    initial = previous.get("history", previous if chunk.reset else None)
                boundary = await self._boundary(chunk, initial, cursor["stamp"])
                if boundary > chunk.end:
                    # A restart or file reset during a multi-page replay must retain
                    # the original boundary, even after the first page commits.
                    cursor["history"] = {"offset": boundary, "signature": initial["signature"]}
                page = SessionBatch(
                    key,
                    path,
                    previous,
                    cursor,
                    records(data, chunk.start),
                    boundary=boundary,
                    reset=chunk.reset,
                )
                await self.journal.commit(scope, page)
                offsets[chunk.path] = chunk.end
                files += 1
                self.sessions[path] = key
                self.journal.baseline.pop(path, None)
            except Exception as exc:
                failures += 1
                self._paused(chunk.path, f"{type(exc).__name__}: {exc}")
        self._reader.ack(batch, offsets)
        return {"files": files, "failed_files": failures, "has_more": batch.has_more, "source_ready": True}
