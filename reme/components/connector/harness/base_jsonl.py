"""Incremental JSONL input. Rust owns file identity, byte offsets and cancellation."""

import asyncio
import json
from io import BytesIO
from pathlib import Path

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

        return RemeJsonlWatcher(self.root, pattern=self.pattern)

    async def _restore(self, scope):
        journal = self.journal
        self.sessions = {path: key for key, path in journal.paths.items()}
        if self.root.exists():
            self._reader = self.open_reader()
        if journal.needs_baseline:
            sources = {}
            if self._reader:
                await self._read_native(self._reader.baseline)
                files = json.loads(self._reader.checkpoint())["files"]
                sources = {Path(path).as_posix(): cursor for path, cursor in files.items() if cursor["offset"]}
                # Replay history to reconstruct turns still open at the boundary.
                self._reader.close()
                self._reader = self.open_reader()
            await journal.save_baseline(scope, sources)
        for path in self.sessions:
            journal.baseline.pop(path, None)
        if self._reader and self.sessions:
            self._reader.restore_files(encode({path: journal.cursors[key] for path, key in self.sessions.items()}))

    async def _boundary(self, chunk):
        initial = self.journal.baseline.get(chunk.path.as_posix())
        if not initial:
            return -1
        boundary = initial["offset"]
        try:
            if boundary <= chunk.end:
                if json.loads(chunk.cursor_at(boundary))["signature"] == initial["signature"]:
                    return boundary
            elif chunk.stamp.size >= boundary:
                await self._read_native(lambda: self._reader.previous_record(chunk.path, encode(initial)))
                return boundary
        except ValueError:
            pass  # The file was replaced or truncated before the first commit.
        return -1

    async def _poll(self, scope):
        if not self.root.exists():
            return {"files": 0, "failed_files": 0, "has_more": False}
        if self._reader is None:
            await self._restore(scope)
        batch = await self._read_native(self._reader.poll)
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
                page = SessionBatch(
                    key,
                    path,
                    previous,
                    json.loads(chunk.cursor_at(chunk.end)),
                    records(data, chunk.start),
                    boundary=await self._boundary(chunk),
                    reset=chunk.reset,
                )
                await self.journal.commit(scope, page)
                offsets[chunk.path] = chunk.end
                files += 1
                self.sessions[path] = key
                self.journal.baseline.pop(path, None)
            except Exception as exc:
                failures += 1
                self.logger.warning(f"Paused {chunk.path}: {type(exc).__name__}: {exc}")
        self._reader.ack(batch, offsets)
        return {"files": files, "failed_files": failures, "has_more": batch.has_more}
