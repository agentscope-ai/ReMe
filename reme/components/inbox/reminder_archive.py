"""Closed reminders and subsequent channel receipts in versioned JSONL files."""

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from ...schema.file_path import RemePath
from ...schema.file_system import FileBlob, FileSystemError
from ..file_system.records import existing, save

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
        and (since is None or not entry.mtime or entry.mtime >= since.replace(microsecond=0))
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


async def _index(inbox, version, since):
    """Only trust an index matching the current inbox. Keep authoritative receipts in the archive."""
    async with inbox.files() as files:
        blob = await existing(files, inbox.recent_path)
    if blob and version:
        try:
            data = json.loads(blob.data)
            if data["version"] == version and isinstance(data["reads"], dict):
                reads = {}
                for key, (source, stamp) in data["reads"].items():
                    inbox._validate_id(key)
                    if datetime.fromisoformat(stamp) >= since:
                        reads[key] = [source, stamp]
                return blob, reads
        except (KeyError, TypeError, ValueError):
            pass
    return blob, None


async def index_reads(inbox, previous, version, closed):
    """Carry the index forward on writes. Rebuild a missing index on the next close."""
    try:
        since = inbox._now() - RECENT_WINDOW
        blob, reads = await _index(inbox, previous, since)
        if reads is None:
            if previous and not closed:
                return
            async with inbox.files() as files:
                rows = await history(files, inbox.records_dir, since) if previous else {}
            reads = {key: [row["source"], row["agent_read_at"]] for key, row in rows.items()}
        if closed and closed["agent_read_at"] and is_recent(closed, since):
            reads[closed["notice_id"]] = [closed["source"], closed["agent_read_at"]]
        async with inbox.files() as files:
            await save(files, inbox.recent_path, {"version": version, "reads": reads}, blob)
    except (FileSystemError, OSError, ValueError, KeyError, TypeError) as exc:
        inbox.logger.warning(f"Could not update recent reminders: {exc}")


async def recent_reads(inbox, version, source, since):
    try:
        _, reads = await _index(inbox, version, since)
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
    async def load(cls, inbox, key, *, prefix=None, since=None):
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
            _apply(rows, blob.data, prefix or key)
            last = cls(None, path, blob, None)
        last.row = rows.get(key)
        if since is not None and not last.row:
            last.row = next((row for row in rows.values() if is_recent(row, since)), None)
        return last

    async def append(self, inbox, event):
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        limit = min(inbox.record_capacity, _PAGE_BYTES)
        previous = self.previous
        async with inbox.files() as files:
            if self.next_path and len(previous.data) + len(line) > limit:
                await save(files, self.next_path, line, None)
            else:
                await save(files, self.path, previous.data + line if previous else line, previous)
