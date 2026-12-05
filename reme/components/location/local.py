"""Append-only workspace location history."""

import asyncio
from base64 import urlsafe_b64decode, urlsafe_b64encode
from bisect import insort
from dataclasses import dataclass
from datetime import UTC, datetime
import hmac
from itertools import islice
import os
import re
import secrets

from ._areas import LocationAreas
from .base import LOCATION_DIR, BaseLocationHistory, InvalidLocationSnapshot, LocationConflict
from ...core.registry import R
from ...schema.location import LocationInput, LocationQuery, LocationRecord
from ...utils.async_utils import complete_in_thread
from ...utils.files.workspace_files import WorkspaceFiles

LOCATION_SEGMENT_SIZE = 1000
_SEGMENT = re.compile(r"([0-9]{6,})\.jsonl")


@dataclass(frozen=True)
class _Entry:
    record: LocationRecord
    path: str
    line: int

    @property
    def order(self) -> tuple[datetime, int]:
        """Return the stable position in the chronological view."""
        return self.record.captured_at, self.record.seq

    def receipt(self) -> dict:
        """Reference the durable record without repeating its contents."""
        return {"id": str(self.record.id), "seq": self.record.seq, "path": self.path, "line": self.line}


@R.register("local")
class LocalLocationHistory(BaseLocationHistory):
    """Own one workspace journal and its rebuildable in-memory view."""

    def __init__(self, *, boundary_file: str = "", **kwargs):
        super().__init__(**kwargs)
        self._boundary_file = boundary_file
        self._files = WorkspaceFiles(self.workspace_path)
        self._directory = self.workspace_path / LOCATION_DIR
        self._operation = asyncio.Lock()
        self._writer: int | None = None
        self._seq = 0
        self._segment = 1
        self._lines = 0
        self._entries = {}
        self._by_time: list[_Entry] = []
        self._snapshot_key = b""
        self._areas: LocationAreas | None = None
        self._error: str | None = None

    async def _start(self) -> None:
        try:
            await complete_in_thread(self._open)
        except (OSError, ValueError) as error:
            self._error = str(error)
            await self._close()
            self.logger.warning(f"Location history unavailable: {error}")

    @property
    def available(self) -> bool:
        """Whether this instance holds a usable history."""
        return self._writer is not None and self._error is None

    async def _close(self) -> None:
        async with self._operation:
            if self._writer is not None:
                os.close(self._writer)
                self._writer = None

    def _open(self) -> None:
        self._directory = self._files.checked(self._directory)
        if self.app_context is not None:
            config = self.app_context.app_config
            for directory in (config.resource_dir, config.daily_dir, config.digest_dir):
                target = (self.workspace_path / directory).resolve() if directory else None
                if target and (self._directory.is_relative_to(target) or target.is_relative_to(self._directory)):
                    self._error = "Location history overlaps a monitored workspace directory"
                    self.logger.warning(self._error)
                    return
        self._directory.mkdir(mode=0o700, exist_ok=True)
        lock = self._files.checked(self._directory / ".lock")
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            if os.name == "nt":
                import msvcrt

                if not os.fstat(fd).st_size:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            self._error = "Location history is already open for writing"
            self.logger.warning(self._error)
            return

        self._writer = fd
        self._snapshot_key = secrets.token_bytes(32)
        self._seq = 0
        self._segment = 1
        self._lines = 0
        self._entries.clear()
        self._by_time.clear()
        self._error = None
        self._areas = None
        self._load()
        if self._boundary_file:
            try:
                self._areas = LocationAreas(self._files, self._files.path(self._boundary_file))
            except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
                self.logger.warning(f"Offline location boundaries unavailable: {error}")

    def _load(self) -> None:
        segments = sorted(
            ((int(match[1]), path) for path in self._directory.iterdir() if (match := _SEGMENT.fullmatch(path.name))),
        )
        for number, path in segments:
            line = 0
            try:
                if not number or path.name != f"{number:06d}.jsonl":
                    raise ValueError("invalid segment number")
                records = self._files.iter_jsonl(path, incomplete_ok=(number, path) == segments[-1])
                for row in records:
                    line += 1
                    record = LocationRecord.model_validate(row)
                    if line > LOCATION_SEGMENT_SIZE or record.seq <= self._seq or record.id in self._entries:
                        raise ValueError("invalid segment sequence")
                    entry = _Entry(record, self.to_workspace_relative(path), line)
                    self._entries[record.id] = entry
                    self._by_time.append(entry)
                    self._seq = record.seq
            except (OSError, ValueError) as error:
                raise ValueError(f"Invalid location history in {path.name} near line {max(line, 1)}") from error
            self._segment, self._lines = number, line
        self._by_time.sort(key=lambda entry: entry.order)

    def _require_open(self) -> None:
        if self._error or self._writer is None:
            raise RuntimeError(self._error or "Location history is unavailable")

    async def append(self, fix: LocationInput) -> dict:
        """Acknowledge the same durable line when a client retries."""
        async with self._operation:
            self._require_open()
            return await complete_in_thread(self._append, fix)

    def _append(self, fix: LocationInput) -> dict:
        if (entry := self._entries.get(fix.id)) is not None:
            if entry.record.model_dump(include=set(LocationInput.model_fields)) != fix.model_dump():
                raise LocationConflict("The location ID already exists with different data")
            return entry.receipt()
        segment = self._segment
        if self._lines == LOCATION_SEGMENT_SIZE:
            self._files.recover_jsonl_tail(self._directory / f"{segment:06d}.jsonl")
            segment += 1
        line = self._lines + 1 if segment == self._segment else 1
        path = self._directory / f"{segment:06d}.jsonl"
        record = LocationRecord(**fix.model_dump(), seq=self._seq + 1, received_at=datetime.now(UTC))
        self._files.append_jsonl(path, record.model_dump(mode="json"))
        entry = _Entry(record, self.to_workspace_relative(path), line)
        self._entries[record.id] = entry
        insort(self._by_time, entry, key=lambda row: row.order)
        self._seq, self._segment, self._lines = record.seq, segment, line
        return entry.receipt()

    def _encode(self, seq: int, device: str) -> str:
        payload = f"{seq}:{device}".encode()
        signature = hmac.digest(self._snapshot_key, payload, "sha256")
        return urlsafe_b64encode(signature + payload).decode()

    def _decode(self, snapshot: str, device: str) -> int:
        try:
            value = urlsafe_b64decode(snapshot)
            payload = value[32:]
            if not hmac.compare_digest(value[:32], hmac.digest(self._snapshot_key, payload, "sha256")):
                raise ValueError
            seq, saved_device = payload.decode().split(":", 1)
            if saved_device != device:
                raise ValueError
            return int(seq)
        except ValueError as error:
            raise InvalidLocationSnapshot("Location snapshot expired or changed. Start from the first page.") from error

    async def list(self, query: LocationQuery) -> dict:
        """Read a stable page, including late-arriving fixes only on a fresh snapshot."""
        async with self._operation:
            self._require_open()
            return await complete_in_thread(self._list, query)

    def _list(self, query: LocationQuery) -> dict:
        device = str(query.device_id or "")
        seq = self._decode(query.snapshot, device) if query.snapshot else self._seq
        rows = (
            entry
            for entry in reversed(self._by_time)
            if entry.record.seq <= seq and (query.device_id is None or entry.record.device_id == query.device_id)
        )
        end = min(len(self._by_time), query.offset + query.limit + 1)
        entries = list(islice(rows, query.offset, end)) if query.offset < end else []
        items = []
        for entry in entries[: query.limit]:
            record = entry.record
            area = self._areas.resolve(record.longitude, record.latitude, record.accuracy_m) if self._areas else None
            items.append(
                {"record": record.model_dump(mode="json"), "path": entry.path, "line": entry.line, "area": area},
            )
        return {
            "items": items,
            "next_offset": query.offset + query.limit if len(entries) > query.limit else None,
            "snapshot": query.snapshot or self._encode(seq, device),
        }
