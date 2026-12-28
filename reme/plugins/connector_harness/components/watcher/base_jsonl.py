"""Incremental JSONL input. Rust owns file identity, byte offsets and cancellation."""

import asyncio
import json
import os
import stat
from dataclasses import replace
from fnmatch import fnmatchcase
from io import BytesIO
from pathlib import Path
from time import time_ns

from pydantic import Field

from ...sessions.transcript import encode
from .base import BaseHarnessWatcher, WatcherSettings, decode_json
from .journal import InvalidTail
from .jsonl_replay import HistoryCache, JsonlBatch, records


def _unsigned(value, bits=64):
    return type(value) is int and 0 <= value < 1 << bits


def _position(cursor):
    signature = cursor.get("signature")
    return (
        _unsigned(cursor.get("offset"))
        and isinstance(signature, list)
        and len(signature) == 32
        and all(_unsigned(byte, 8) for byte in signature)
    )


def _validate_checkpoint(path, pattern, cursor):
    # Reject one damaged input here, before restore_files validates the whole map.
    path.encode("utf-8")
    parts = path.split("/")
    rules = pattern.split("/")
    if (
        Path(path).as_posix() != path
        or len(parts) != len(rules)
        or any(
            name in ("", ".", "..", "~") or "\0" in name or not fnmatchcase(name, rule)
            for name, rule in zip(parts, rules)
        )
    ):
        raise ValueError("Invalid JSONL source path")
    stamp = cursor["stamp"]
    identity = stamp["identity"]
    mtime = stamp["mtime_ns"]
    if (
        not isinstance(identity, list)
        or len(identity) != 2
        or not all(_unsigned(value) for value in identity)
        or type(mtime) is not int
        or not -(1 << 127) <= mtime < 1 << 127
        or not _unsigned(stamp["size"])
        or not _position(cursor)
        or not 0 < cursor["offset"] <= stamp["size"]
    ):
        raise ValueError("Invalid JSONL cursor")
    if "history" in cursor:
        history = cursor["history"]
        if not isinstance(history, dict) or not _unsigned(history.get("offset")):
            raise ValueError("Invalid JSONL history boundary")
        if not cursor["offset"] < history["offset"] <= stamp["size"] or not (
            _position(history) or history.get("identity") == identity
        ):
            raise ValueError("Invalid JSONL history checkpoint")


class _RootChanged(Exception):
    """The pending batch no longer belongs to the configured directory."""


class JsonlSettings(WatcherSettings):
    max_record_bytes: int = Field(default=20 << 20, gt=0, strict=True)


class BaseJsonlWatcher(BaseHarnessWatcher):
    pattern: str
    _reader = None

    settings_model = JsonlSettings

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_record_bytes = self.settings.max_record_bytes
        self._history_cache = HistoryCache()

    @property
    def journal_root(self):
        # Never assign a replacement link's target to the journal, even on restart.
        return self.root.parent.resolve() / self.root.name

    def _root_stat(self):
        try:
            info = self.root.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return None
        if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return None
        if self.journal_root != Path(self.journal.root):
            return None
        return info

    def check_source(self):
        current = self._root_stat()
        if current is None or not os.path.samestat(current, self._reader_root):
            raise _RootChanged
        return current

    def _bind_reader(self):
        # The native reader canonicalizes the path and retains an open directory.
        # Check the resolved location and detect a move away and back during open.
        before = self.check_source()
        try:
            self._reader = self.open_reader()
            resolved = Path(self._reader.root).lstat()
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise _RootChanged from exc
        after = self.check_source()
        if not os.path.samestat(before, resolved) or before.st_ctime_ns != after.st_ctime_ns:
            raise _RootChanged

    def _close_reader(self):
        self._history_cache = HistoryCache()
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    async def _close(self):
        self._close_reader()
        await super()._close()

    async def _read_native(self, operation):
        self.check_source()
        task = asyncio.create_task(asyncio.to_thread(operation))
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            getattr(operation, "__self__", self._reader).cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        self.check_source()
        return result

    def session_id(self, first, fallback):
        return first.get("sessionId") or fallback

    def open_reader(self):
        return self._reader_for(self.pattern)

    def _reader_for(self, pattern):
        from reme_engine import RemeJsonlWatcher

        limits = {"max_record_bytes": self.max_record_bytes, "max_scan_bytes": max(32 << 20, self.max_record_bytes)}
        return RemeJsonlWatcher(self.root, pattern=pattern, limits=limits)

    async def _restore(self, scope):
        journal = self.journal
        self.sessions = {}
        for key, path in journal.paths.items():
            try:
                _validate_checkpoint(path, self.pattern, journal.cursors[key])
            except (KeyError, TypeError, ValueError) as exc:
                self._paused(path, f"Invalid saved cursor: {exc}")
                # Leave the original on disk. Journal.commit will reject a missing
                # previous position if the source is encountered again.
                del journal.cursors[key]
                continue
            self.sessions[path] = key
            journal.baseline.pop(path, None)

    async def _initial_sources(self, since):
        from reme_engine import RemeFileWatcher

        # Discovery does not decode records. Freeze each file's size before any
        # oversized or incomplete line can make the JSONL baseline fail.
        with RemeFileWatcher(self.root, pattern=self.pattern) as inventory:
            delta = await self._read_native(inventory.poll)
            files = inventory.snapshot()
        sources = {
            Path(path).as_posix(): {"offset": stamp.size, "identity": list(stamp.identity)}
            for path, stamp in files.items()
            if stamp.size and (since is None or stamp.mtime_ns <= since)
        }
        for error in delta.errors:
            sources[Path(error.path).as_posix()] = None
        return sources

    async def _initial_boundary(self, scope, chunk, stamp):
        path = chunk.path.as_posix()
        initial = self.journal.baseline[path]
        if initial is None:
            # A previously unreadable file establishes its own boundary.
            initial = {"offset": stamp["size"], "identity": stamp["identity"]}
        if "identity" in initial:
            if initial["identity"] != stamp["identity"] or stamp["size"] < initial["offset"]:
                raise ValueError("Source changed before its initial boundary could be verified")
            if chunk.end < initial["offset"] == stamp["size"]:
                # Only an unfinished page needs a separate native end cursor.
                # Isolate incomplete or oversized tails to this exact file.
                with self._reader_for(path) as reader:
                    await self._read_native(reader.baseline)
                    cursor = json.loads(reader.checkpoint())["files"][str(chunk.path)]
                if cursor["stamp"] != stamp:
                    raise ValueError("Source changed during history scan")
                initial = {"offset": cursor["offset"], "signature": cursor["signature"]}
        if initial != self.journal.baseline[path]:
            self.journal.baseline[path] = initial
            await self.journal.save_baseline(scope, self.journal.baseline)
        return initial

    async def _open(self, scope, root):
        journal = self.journal
        self._reader_root = root
        self._bind_reader()
        since = journal.waiting_since_ns
        if journal.needs_baseline or since is not None:
            # An absent root may be a disconnected mount. Keep its old logs behind
            # the history boundary, while collecting files first written after startup.
            created = getattr(root, "st_birthtime", None)
            if since is not None and created is not None and created * 1_000_000_000 <= since:
                since = None
            sources = await self._initial_sources(since)
            self.check_source()
            await journal.save_baseline(scope, sources)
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
        if "identity" in initial:
            # The cutoff may fall inside a record. A line is historical only
            # when its terminating LF was already present at discovery.
            if initial["identity"] != stamp["identity"] or stamp["size"] < boundary:
                raise ValueError("Source changed before its initial boundary could be verified")
            return boundary
        # Never reinterpret the unscanned suffix as new messages. Check the
        # cutoff on reset and again when we reach it, even after an append.
        if boundary <= chunk.end:
            if json.loads(chunk.cursor_at(boundary))["signature"] != initial["signature"]:
                raise ValueError("JSONL history changed at the initial boundary")
        elif not chunk.start:
            candidate = encode({**initial, "stamp": stamp})
            await self._read_native(lambda: self._reader.previous_record(chunk.path, candidate))
        return boundary

    def _paused(self, path, reason):
        if "JSONL record exceeds the byte limit" in reason:
            name = self.app.registry.full_name("components.connector", self.name) if self.app else self.name
            reason += (
                f" ({self.max_record_bytes} bytes including LF). Review the record and restart with a larger "
                f"components.connector.{name}.settings.max_record_bytes to resume from the saved position."
            )
        self.logger.warning(f"Paused {path}: {reason}")

    async def _poll(self, scope):
        report = {"files": 0, "failed_files": 0, "has_more": False, "source_ready": False}
        started = time_ns()
        # Retry one replacement immediately, but never spin on a rotating source.
        for _ in range(2):
            root = self._root_stat()
            if root is not None:
                try:
                    if self._reader is None or not os.path.samestat(root, self._reader_root):
                        self._close_reader()
                        await self._open(scope, root)
                    await self._collect_pages(scope, report)
                    return report
                except _RootChanged:
                    pass
            self._close_reader()
            # Missing or replaced during the first scan. Keep the original start time.
            if self.journal.needs_baseline:
                await self.journal.save_baseline(scope, {}, waiting_since_ns=started)
            if root is None:
                break
        return report

    async def _collect_pages(self, scope, report):
        batch = await self._read_native(self._reader.poll)
        for error in batch.errors:
            self._paused(error.path, error.message)
        report["failed_files"] += len(batch.errors)
        offsets = {}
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
                    # Only a readable header can establish ownership and subagent policy.
                    header = next((line for line in BytesIO(data) if not line.isspace()), None)
                    if header is None:
                        continue
                    session = self.session_id(decode_json(header), key or chunk.path.stem)
                    if key is not None and session != key:
                        raise ValueError("JSONL session changed at an existing path")
                    key = session
                await self._commit_chunk(scope, chunk, data, key, offsets)
                report["files"] += 1
            except _RootChanged:
                raise
            except Exception as exc:
                report["failed_files"] += 1
                self._paused(chunk.path, f"{type(exc).__name__}: {exc}")
        self.check_source()
        self._reader.ack(batch, offsets)
        report.update(has_more=batch.has_more, source_ready=True)

    async def _commit_chunk(self, scope, chunk, data, key, offsets):
        path = chunk.path.as_posix()
        previous = self.journal.cursors.get(key)
        if not chunk.reset and chunk.start != (previous or {}).get("offset", 0):
            raise ValueError("Unexpected JSONL offset")
        cursor = json.loads(chunk.cursor_at(chunk.end))
        initial = previous.get("history") if previous else None
        if not previous and path in self.journal.baseline:
            initial = await self._initial_boundary(scope, chunk, cursor["stamp"])
        boundary = await self._boundary(chunk, initial, cursor["stamp"])
        if boundary > chunk.end:
            cursor["history"] = initial
        page = JsonlBatch(
            key,
            path,
            previous,
            cursor,
            records(data, chunk, boundary > chunk.end),
            tail=cursor["stamp"]["size"],
            boundary=boundary,
            reset=chunk.reset,
        )
        try:
            await self.journal.commit(scope, page)
        except InvalidTail:
            # A producer may end every poll with a bad record. Publish the verified
            # prefix and keep the last line pending, including across a restart.
            length = data.rfind(b"\n", 0, -1) + 1
            if length:
                end = chunk.start + length
                cursor = json.loads(chunk.cursor_at(end))
                if boundary > end:
                    cursor["history"] = initial
                page = replace(page, cursor=cursor, records=records(data[:length], chunk, boundary > end))
                await self.journal.commit(scope, page)
            raise
        finally:
            # A metadata cleanup error after publication must not rewind the reader.
            if self.journal.cursors.get(key) is page.cursor:
                offsets[chunk.path] = page.cursor["offset"]
                self.sessions[path] = key
                self.journal.baseline.pop(path, None)
