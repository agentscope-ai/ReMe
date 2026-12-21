"""Personal reminders have independent producer and recipient permissions."""

import json
import re
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import uuid4

from ...core.registry import R
from ...schema.file_system import FileSystemError, WriteCondition
from ...schema.notice import Notice
from ..file_system.records import existing, writable
from .base import BaseInbox
from .reminder_archive import (
    RECENT_WINDOW,
    ArchiveEntry,
    history,
    index_reads,
    is_recent,
    recent_reads,
)

_RECEIPTS = ("agent_read_at", "delivered_at", "user_read_at")
# A quoted UTC timestamp with microseconds replaces JSON null.
_RECEIPT_GROWTH = len('"2000-01-01T00:00:00.000000+00:00"') - len("null")


@R.register("reme")
class ReMeInbox(BaseInbox):
    records_name = "archive"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.recent_path = self.root.child("recent.json")
        self.scope = writable(self.state_path, self.records_dir, self.recent_path)

    @staticmethod
    def _now():
        return datetime.now(UTC)

    @staticmethod
    def _validate_id(notice_id):
        if not re.fullmatch(r"n_[0-9a-f]{64}", notice_id or ""):
            raise ValueError("Invalid notice_id")

    @property
    def record_capacity(self):
        limits = self.file_system.limits
        return min(limits.max_file_bytes, limits.max_total_read_bytes, limits.max_total_write_bytes)

    async def _pending(self, files):
        blob = await existing(files, self.state_path)
        return (json.loads(blob.data), blob.version) if blob else ({}, None)

    async def _write_pending(self, rows, version, *, closed=None):
        condition = WriteCondition("version", version) if version is not None else WriteCondition("missing")
        data = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        # A full inbox must still fit after all pending reminders receive their receipts.
        missing = sum(row[field] is None for row in rows.values() if row["status"] == "pending" for field in _RECEIPTS)
        if len(data) + missing * _RECEIPT_GROWTH > self.record_capacity:
            raise FileSystemError("limit_exceeded", "Pending reminders exceed the inbox capacity")
        async with self.files() as files:
            saved = await files.write_bytes(self.state_path, data, condition=condition)
        await index_reads(self, version, saved.version, closed)
        return saved.version

    async def _finish(self, rows, key, version):
        entry = await ArchiveEntry.load(self, key)
        if entry.row is None:
            await entry.append(self, rows[key])
        closed = rows.pop(key)
        await self._write_pending(rows, version, closed=closed)

    async def _change(self, key, change, *, source=None):
        self._validate_id(key)
        async with self.mutex:
            async with self.files() as files:
                rows, version = await self._pending(files)
            entry = None if key in rows else await ArchiveEntry.load(self, key)
            row = entry.row if entry else rows[key]
            if row is None or (source is not None and row["source"] != source):
                raise PermissionError("Unknown reminder")
            changed = change(row.copy())

            # Retry an interrupted close only after validating a write to this same reminder.
            if key in rows and row["status"] != "pending":
                await self._finish(rows, key, version)
                if row != changed:
                    entry = await ArchiveEntry.load(self, key)
            if row == changed:
                return row
            if entry:
                # Only late channel receipts can change an archived reminder.
                event = {name: value for name, value in changed.items() if value != row.get(name)}
                await entry.append(self, {"notice_id": key, **event})
                return changed

            rows[key] = changed
            version = await self._write_pending(rows, version)
            if changed["status"] != "pending":
                await self._finish(rows, key, version)
            return changed

    async def record_receipt(self, notice_id, kind):
        """Trusted channel receipts can arrive after processing or cancellation."""
        if kind not in ("delivered", "user_read"):
            raise ValueError("Unknown receipt")
        field = kind + "_at"

        def receive(row):
            row[field] = row[field] or self._now().isoformat()
            return row

        return await self._change(notice_id, receive)

    async def manage(self, action="list", *, source=None, **args):
        """Only the active sender may submit or cancel. Only the recipient may acknowledge."""
        if action == "list":
            return await self._list(source, **args)
        if action == "add" and source:
            return await self._add(source, **args)
        if action == "cancel" and source:
            return await self._close_reminder("cancelled", source, **args)
        if action == "mark_read" and source is None:
            return await self._close_reminder("read", source, **args)
        raise PermissionError("Reminder action is unavailable")

    async def _list(self, source, *, status=None, notice_id=None, include_read_hours=None):
        if include_read_hours is not None:
            if not source:
                raise PermissionError("Only senders can include recent reads")
            if status is not None or notice_id is not None:
                raise ValueError("Omit status and notice_id when including recent reads")
            if type(include_read_hours) is not int or not 1 <= include_read_hours <= 24:
                raise ValueError("include_read_hours must be an integer from 1 to 24")
        if notice_id is not None:
            self._validate_id(notice_id)
        if status is None:
            status = "all" if notice_id else "pending"

        async with self.mutex:
            async with self.files() as files:
                rows, version = await self._pending(files)
                if notice_id is None and status != "pending":
                    rows.update(await history(files, self.records_dir))
            if notice_id:
                row = rows.get(notice_id)
                if row is None and status != "pending":
                    row = (await ArchiveEntry.load(self, notice_id)).row
                rows = {notice_id: row} if row else {}
            if include_read_hours:
                since = self._now() - timedelta(hours=include_read_hours)
                rows.update(await recent_reads(self, version, source, since))

        def matches(row):
            if source is not None and row["source"] != source:
                return False
            if include_read_hours and row["status"] == "read":
                return is_recent(row, since)
            return status == "all" or row["status"] == status

        return sorted(filter(matches, rows.values()), key=lambda row: (row["priority"], row["received_at"]))

    async def _add(self, source, *, priority, content, batch=None):
        notice = Notice(priority=priority, content=content)
        # Same text routes to the same archive pages. A replay of the same input also gets the same ID.
        prefix = "n_" + sha256(json.dumps([source, notice.content]).encode()).hexdigest()[:32]
        suffix = sha256(json.dumps(batch, sort_keys=True).encode()).hexdigest()[:32] if batch else uuid4().hex
        key = prefix + suffix
        async with self.mutex:
            now = self._now()
            since = now - RECENT_WINDOW
            async with self.files() as files:
                rows, version = await self._pending(files)
            for row in rows.values():
                if row["source"] != source or row["content"] != notice.content:
                    continue
                if row["status"] == "pending" or row["notice_id"] == key or is_recent(row, since):
                    return row
            entry = await ArchiveEntry.load(self, key, prefix=prefix, since=since)
            if entry.row:
                if entry.row["source"] != source or entry.row["content"] != notice.content:
                    raise ValueError("Reminder does not match the archived record")
                return entry.row
            rows[key] = {
                "notice_id": key,
                "source": source,
                "received_at": now.isoformat(),
                "status": "pending",
                "agent_read_at": None,
                "delivered_at": None,
                "user_read_at": None,
                **notice.model_dump(),
            }
            await self._write_pending(rows, version)
            self.wake()
            return rows[key]

    async def _close_reminder(self, status, source, *, notice_id):
        """Only pending reminders can change state. Retrying the same action is safe."""

        def close(row):
            if row["status"] == status:
                return row
            if row["status"] != "pending":
                raise PermissionError("Reminder is no longer pending")
            row["status"] = status
            if status == "read":
                row["agent_read_at"] = self._now().isoformat()
            return row

        return await self._change(notice_id, close, source=source)
