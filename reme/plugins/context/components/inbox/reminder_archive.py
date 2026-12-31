"""Closed reminders and subsequent channel receipts in versioned JSONL files."""

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.runtime.records import existing, save
from reme.plugins.file_system.schema import FileBlob

_PAGE_BYTES = 512 * 1024
RECENT_WINDOW = timedelta(hours=24)


def _apply(rows, data, prefix=""):
    for line in data.splitlines():
        event = json.loads(line)
        key = event["notice_id"]
        if key.startswith(prefix):
            rows.setdefault(key, {}).update(event)


async def history(files, root, since=None):
    paths = [
        entry.path
        async for entry in files.iterdir(root)
        if entry.kind == "file"
        and (since is None or entry.mtime_ns is None or entry.mtime_ns >= int(since.timestamp()) * 10**9)
        and re.fullmatch(r"(?:[0-9a-f]{2}){1,32}\.jsonl", entry.path.name)
    ]
    rows = {}
    # Shorter prefixes contain earlier events, including the original reminder.
    for path in sorted(paths, key=lambda path: len(path.name)):
        _apply(rows, await files.collect(path))
    if since is None:
        return rows
    # A late receipt can be on a newer page than the reminder it belongs to.
    return {k: r for k, r in rows.items() if r.get("agent_read_at") and is_recent(r, since)}


def is_recent(row, since):
    """Measure from consumption for reads and from submission for cancelled reminders."""
    return datetime.fromisoformat(row["agent_read_at"] or row["received_at"]) >= since


async def _index(inbox, token, since):
    """Only trust an index matching the current inbox. Keep authoritative receipts in the archive."""
    async with inbox.files() as files:
        blob = await existing(files, inbox.recent_path)
    if blob and token:
        try:
            data = json.loads(blob.data)
            if data["change_token"] == token and isinstance(data["reads"], dict):
                reads = {}
                for key, (source, stamp) in data["reads"].items():
                    inbox._validate_id(key)
                    if datetime.fromisoformat(stamp) >= since:
                        reads[key] = [source, stamp]
                return blob, reads
        except (KeyError, TypeError, ValueError):
            pass
    return blob, None


async def index_reads(inbox, previous, token, closed):
    """Carry matching reads forward, otherwise rebuild from the authoritative archive."""
    try:
        since = inbox._now() - RECENT_WINDOW
        blob, reads = await _index(inbox, previous, since)
        if reads is None:
            # A missing empty inbox says nothing about previously archived reminders.
            async with inbox.files() as files:
                rows = await history(files, inbox.records_dir, since)
            reads = {key: [row["source"], row["agent_read_at"]] for key, row in rows.items()}
        if closed and closed["agent_read_at"] and is_recent(closed, since):
            reads[closed["notice_id"]] = [closed["source"], closed["agent_read_at"]]
        async with inbox.files() as files:
            await save(files, inbox.recent_path, {"change_token": token, "reads": reads}, blob)
    except (FileSystemError, OSError, ValueError, KeyError, TypeError) as exc:
        inbox.file_system.logger.warning(f"Could not update recent reminders: {exc}")


async def recent_reads(inbox, token, source, since):
    try:
        _, reads = await _index(inbox, token, since)
    except (FileSystemError, OSError):
        reads = None
    if reads is None:
        async with inbox.files() as files:
            return await history(files, inbox.records_dir, since)
    rows = {}
    for key, (sender, _) in reads.items():
        if sender == source:
            entry = await ArchiveEntry.load(inbox, key)
            if entry.row:
                rows[key] = entry.row
    return rows


@dataclass
class ArchiveEntry:
    """One reminder and the last page read for a conditional append."""

    row: dict | None
    path: RemePath
    previous: FileBlob | None
    next_path: RemePath | None

    @classmethod
    async def load(cls, inbox, key):
        entry, _ = await cls._lookup(inbox, key, key)
        return entry

    @classmethod
    async def duplicate(cls, inbox, key, prefix, source, content, since):
        """Give exact retries priority, then check other batches of this same reminder."""
        entry, rows = await cls._lookup(inbox, key, prefix)
        if entry.row:
            if entry.row["source"] != source or entry.row["content"] != content:
                raise ValueError("Reminder does not match the archived record")
            return entry.row

        # Only a full content prefix can have siblings split by the batch suffix.
        digest = prefix[2:]
        if entry.previous and len(entry.path.name) >= len(digest) + len(".jsonl"):
            sibling = re.compile(rf"{digest}(?:[0-9a-f]{{2}}){{1,16}}\.jsonl")
            async with inbox.files() as files:
                paths = [
                    item.path
                    async for item in files.iterdir(inbox.records_dir)
                    if item.kind == "file"
                    and sibling.fullmatch(item.path.name)
                    and not key[2:].startswith(item.path.name.removesuffix(".jsonl"))
                ]
            for path in sorted(paths, key=lambda path: len(path.name)):
                async with inbox.files() as files:
                    _apply(rows, await files.collect(path), prefix)
        for row in rows.values():
            if row["source"] == source and row["content"] == content and is_recent(row, since):
                return row
        return None

    @classmethod
    async def _lookup(cls, inbox, key, prefix):
        # A full page splits by the next byte of the hash. Follow only this ID's prefixes.
        rows = {}
        digest = key[2:]
        last = None
        for end in range(2, len(digest) + 1, 2):
            path = inbox.records_dir.child(digest[:end] + ".jsonl")
            # Each versioned page is an independent read. A full history scan keeps one shared budget.
            async with inbox.files() as files:
                blob = await existing(files, path)
            if not blob:
                if last:
                    last.next_path = path
                last = last or cls(None, path, None, None)
                break
            _apply(rows, blob.data, prefix)
            last = cls(None, path, blob, None)
        last.row = rows.get(key)
        return last, rows

    async def append(self, inbox, event):
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        limit = min(inbox.record_capacity, _PAGE_BYTES)
        previous = self.previous
        async with inbox.files() as files:
            if self.next_path and len(previous.data) + len(line) > limit:
                await save(files, self.next_path, line, None)
            else:
                await save(files, self.path, previous.data + line if previous else line, previous)
