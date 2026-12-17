"""Append-only workspace location history."""

import asyncio
import hmac
import json
import re
import secrets
from base64 import urlsafe_b64decode, urlsafe_b64encode
from bisect import insort
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import islice

from ...constants import LOCATION_DIR
from ...core.registry import R
from ...schema.file_path import RemePath
from ...schema.file_system_error import FileSystemError
from ...schema.location import LocationInput, LocationQuery, LocationRecord
from ...schema.storage import WriteCondition
from ...utils.concurrency import complete_in_thread
from ..file_system import BaseFileSystem, CallScope
from ._areas import LocationAreas
from .base import (
    BaseLocationHistory,
    InvalidLocationSnapshot,
    LocationAccessDenied,
    LocationConflict,
)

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

    rebuild_on_dependency_change = True

    def __init__(self, *, file_system="default", boundary_file="", **kwargs):
        super().__init__(**kwargs)
        self.file_system = self.bind(file_system, BaseFileSystem, optional=False)
        self._directory = RemePath.from_relative(LOCATION_DIR)
        self._boundary = (
            (
                RemePath.parse(boundary_file)
                if boundary_file.startswith("remefs://")
                else RemePath.from_relative(boundary_file)
            )
            if boundary_file
            else None
        )
        self._scope = CallScope(
            read_paths=[self._directory, *([self._boundary] if self._boundary else [])], write_paths=[self._directory]
        )
        self._operation = asyncio.Lock()
        self._entries = {}
        self._by_time = []
        self._areas = None
        self._ready = False

    async def _start(self):
        self._seq, self._segment, self._lines = 0, 1, 0
        self._version = None
        self._snapshot_key = secrets.token_bytes(32)
        async with self.file_system.files(scope=self._scope) as files:
            if occupied := await files.exists(self._directory):
                if occupied.kind != "directory":
                    self.logger.warning(f"Location history unavailable: {self._directory} is occupied")
                    return
            await files.mkdir(self._directory, parents=True)
            segments = sorted(
                (
                    info.path
                    for info in [i async for i in files.iterdir(self._directory)]
                    if _SEGMENT.fullmatch(info.path.name)
                ),
                key=lambda p: int(p.name[:-6]),
            )
        for path in segments:
            async with self.file_system.files(scope=self._scope) as files:
                blob = await files.read_blob(path)
            number = int(path.name[:-6])
            if number < 1 or path.name != f"{number:06d}.jsonl":
                raise ValueError("Invalid location segment name")
            self._segment, self._lines, self._version = number, 0, blob.version
            data = blob.data
            if data and not data.endswith(b"\n"):
                if path != segments[-1]:
                    raise ValueError(f"Incomplete location record in sealed segment {path}")
                data = data[: data.rfind(b"\n") + 1]
            for line in data.splitlines():
                record = LocationRecord.model_validate_json(line)
                if record.seq <= self._seq or record.id in self._entries or self._lines >= LOCATION_SEGMENT_SIZE:
                    raise ValueError(f"Invalid location history: {path}")
                self._lines += 1
                self._seq = record.seq
                entry = _Entry(record, str(path), self._lines)
                self._entries[record.id] = entry
                self._by_time.append(entry)
            if len(data) != len(blob.data):
                async with self.file_system.files(scope=self._scope) as files:
                    receipt = await files.write_bytes(path, data, condition=WriteCondition("version", blob.version))
                self._version = receipt.version
        self._by_time.sort(key=lambda entry: entry.order)
        if self._boundary:
            try:
                async with self.file_system.files(scope=self._scope) as files:
                    boundary = await files.read_blob(self._boundary)
                self._areas = await asyncio.to_thread(LocationAreas, json.loads(boundary.data))
            except (FileSystemError, ImportError, ValueError, KeyError, TypeError) as error:
                self.logger.warning(f"Offline location boundaries unavailable: {error}")
        self._ready = True

    @property
    def available(self):
        return self._ready

    async def _close(self):
        async with self._operation:
            self._ready = False
            self._entries.clear()
            self._by_time.clear()
            self._areas = None

    async def _require_access(self, allowed_paths, *, write=False):
        allowed = await self.file_system.map_workspace_paths(allowed_paths)
        if not self._scope.restrict(allowed).allows(self._directory, write=write):
            raise LocationAccessDenied("Location history is outside the allowed workspace paths.")
        if not self.available:
            raise RuntimeError("Location history is unavailable")

    async def append(self, fix, *, allowed_paths=None):
        from ...utils.concurrency import finish_cleanup

        async with self._operation:
            await self._require_access(allowed_paths, write=True)
            if entry := self._entries.get(fix.id):
                if entry.record.model_dump(include=set(LocationInput.model_fields)) != fix.model_dump():
                    raise LocationConflict("The location ID already exists with different data")
                return entry.receipt()
            return await finish_cleanup(self._append(fix))

    async def _append(self, fix):
        new = self._lines >= LOCATION_SEGMENT_SIZE
        segment = self._segment + int(new)
        line = 1 if new else self._lines + 1
        path = self._directory.child(f"{segment:06d}.jsonl")
        record = LocationRecord(**fix.model_dump(), seq=self._seq + 1, received_at=datetime.now(UTC))
        data = (record.model_dump_json() + "\n").encode()
        async with self.file_system.files(scope=self._scope) as files:
            condition = WriteCondition("missing")
            if not new and self._version is not None:
                condition = WriteCondition("version", self._version)
            if line > 1 and files.capabilities(path).native_append:
                info = await files.stat(path)
                if info.size is None or info.size + len(data) > files.call.limits.max_file_bytes:
                    raise FileSystemError("limit_exceeded", "Location segment exceeds the file size limit")
                files.call.consume("max_total_write_bytes", len(data))
                receipt = await files.mutate(path, "append_bytes", data, condition=condition)
            else:
                if line > 1:
                    data = (await files.read_blob(path)).data + data
                receipt = await files.write_bytes(path, data, condition=condition)
        entry = _Entry(record, str(path), line)
        self._entries[record.id] = entry
        insort(self._by_time, entry, key=lambda row: row.order)
        self._seq, self._segment, self._lines, self._version = record.seq, segment, line, receipt.version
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

    async def list(self, query: LocationQuery, *, allowed_paths=None) -> dict:
        """Read a stable page, including late-arriving fixes only on a fresh snapshot."""
        async with self._operation:
            await self._require_access(allowed_paths)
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
