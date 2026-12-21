"""Content-addressed data and manifest pages with one atomic publication pointer per index."""

import asyncio
import hashlib
import json
import logging
import re
from itertools import chain

from ..file_system import CallScope
from ...schema.file_path import validate_portable_filename
from ...schema.file_system import FileSystemError, WriteCondition

END = bytes(32)
HASH = re.compile(r"[0-9a-f]{64}")
BUCKET = re.compile(r"[0-9a-f]{2}")


class InvalidSnapshot(ValueError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def bucket_for(key):
    return digest(key.encode())[:2]


class SnapshotStore:
    def __init__(self, fs, kind, name, settings):
        self.fs = fs
        validate_portable_filename(kind)
        validate_portable_filename(name)
        root = fs.index_dir.child(kind).child(name)
        self.head = root.child("head.bin")
        self.parts = root.child("parts")
        self.writer = fs.storage.update_locks.setdefault(("snapshot", self.head), asyncio.Lock())
        self.scope = CallScope(read_paths=[fs.index_dir], write_paths=[fs.index_dir])
        self.fingerprint = digest(encode(settings))
        self.version = None
        self.buckets = {}
        self.manifest_pages = set()

    async def read_head(self):
        async with self.fs.files(scope=self.scope) as files:
            try:
                info = await files.stat(self.head)
                self.version = info.version
                if info.size != 32:
                    raise InvalidSnapshot("invalid snapshot head")
                blob = await files.read_blob(self.head)
            except FileSystemError as exc:
                if exc.code != "not_found":
                    raise
                self.version = None
                self.manifest_pages.clear()
                return None
        self.version = blob.version
        if len(blob.data) != 32:
            raise InvalidSnapshot("invalid snapshot head")
        pointer = blob.data
        payload = bytearray()
        pages = set()
        while pointer != END:
            page = pointer.hex()
            if page in pages:
                raise InvalidSnapshot("cyclic manifest")
            pages.add(page)
            data = await self.read_page(page)
            if len(data) <= 32:
                raise InvalidSnapshot("truncated manifest page")
            pointer = data[:32]
            payload.extend(memoryview(data)[32:])
        self.manifest_pages = pages
        manifest = json.loads(payload)
        if not isinstance(manifest, dict) or manifest.get("settings") != self.fingerprint:
            raise InvalidSnapshot("index settings changed")
        buckets = manifest.get("buckets")
        if not isinstance(buckets, dict) or not all(
            BUCKET.fullmatch(key)
            and isinstance(pages, list)
            and pages
            and all(isinstance(page, str) and HASH.fullmatch(page) for page in pages)
            for key, pages in buckets.items()
        ):
            raise InvalidSnapshot("invalid bucket map")
        return buckets

    async def read_page(self, page):
        async with self.fs.files(scope=self.scope) as files:
            try:
                blob = await files.read_blob(self.parts.child(page + ".bin"))
            except FileSystemError as exc:
                if exc.code == "not_found":
                    raise InvalidSnapshot(f"missing snapshot page {page}") from exc
                if exc.code == "limit_exceeded":
                    raise InvalidSnapshot(f"snapshot page exceeds current limits: {page}") from exc
                raise
        if digest(blob.data) != page:
            raise InvalidSnapshot(f"snapshot page checksum mismatch {page}")
        return blob.data

    async def _write_page(self, data):
        page = digest(data)
        path = self.parts.child(page + ".bin")
        # A publisher reusing previously retired content acquires a fresh storage version.
        # A collector holding the previous version can then only delete the retired copy.
        async with self.fs.files(scope=self.scope) as files:
            await files.write_bytes(path, data)
        return page

    @property
    def page_size(self):
        limits = self.fs.limits
        return min(limits.max_file_bytes, limits.max_total_read_bytes, limits.max_total_write_bytes)

    async def stage(self, chunks):
        """Pack an ordered byte stream, keeping ordinary records together when possible."""
        async with self.fs.files(scope=self.scope) as files:
            await files.mkdir(self.parts, parents=True)
        size = self.page_size
        pages, buffer = [], bytearray()
        for chunk in chunks:
            if buffer and len(buffer) + len(chunk) > size:
                pages.append(await self._write_page(bytes(buffer)))
                buffer.clear()
            for offset in range(0, len(chunk), size):
                piece = chunk[offset : offset + size]
                if len(piece) == size:
                    pages.append(await self._write_page(piece))
                else:
                    buffer.extend(piece)
        if buffer:
            pages.append(await self._write_page(bytes(buffer)))
        return pages

    async def read_rows(self, pages):
        """Recover JSONL incrementally, including UTF-8 records spanning physical pages."""
        pending = bytearray()
        for page in pages:
            data = await self.read_page(page)
            start = 0
            while (end := data.find(b"\n", start)) >= 0:
                pending.extend(memoryview(data)[start:end])
                yield json.loads(pending)
                pending.clear()
                start = end + 1
            pending.extend(memoryview(data)[start:])
        if pending:
            raise InvalidSnapshot("unterminated JSONL record")

    async def publish(self, changed, *, replace=False):
        if not self.fs.storage.capabilities.atomic_replace:
            raise FileSystemError("unsupported_operation", "index snapshots require atomic manifest replacement")
        async with self.fs.files(scope=self.scope) as files:
            await files.mkdir(self.parts, parents=True)
        buckets = {} if replace else self.buckets.copy()
        for key, pages in changed.items():
            if pages is None:
                buckets.pop(key, None)
            else:
                buckets[key] = pages
        size = self.page_size - 32
        if size < 1:
            raise FileSystemError("limit_exceeded", "snapshot pages require at least 33 bytes")
        manifest = encode({"settings": self.fingerprint, "buckets": buckets})
        pointer, pages = END, set()
        for offset in reversed(range(0, len(manifest), size)):
            page = await self._write_page(pointer + manifest[offset : offset + size])
            pages.add(page)
            pointer = bytes.fromhex(page)
        previous = self.live_pages
        condition = WriteCondition("missing") if self.version is None else WriteCondition("version", self.version)
        async with self.fs.files(scope=self.scope) as files:
            receipt = await files.write_bytes(self.head, pointer, condition=condition)
        self.version, self.buckets, self.manifest_pages = receipt.version, buckets, pages

        await self._collect(None if replace else previous - self.live_pages)

    @property
    def live_pages(self):
        return self.manifest_pages.union(chain.from_iterable(self.buckets.values()))

    async def _collect(self, candidates=None):
        """Cleanup is best effort once the head is durable. A restart retries orphan collection."""
        try:
            async with self.fs.files(scope=self.scope) as files:
                if candidates is None:
                    if not await files.exists(self.parts):
                        return
                    live = self.live_pages
                    retired = {
                        item.path: item.version
                        async for item in files.iterdir(self.parts, maintenance=True)
                        if item.kind == "file"
                        and item.path.name.endswith(".bin")
                        and HASH.fullmatch(item.path.name[:-4])
                        and item.path.name[:-4] not in live
                    }
                else:
                    retired = {}
                    for page in candidates:
                        path = self.parts.child(page + ".bin")
                        if info := await files.exists(path):
                            retired[path] = info.version
            for path, version in retired.items():
                if version is None:
                    continue
                try:
                    async with self.fs.files(scope=self.scope) as files:
                        await files.unlink(path, version=version)
                except FileSystemError as exc:
                    if exc.code not in {"file_conflict", "not_found"}:
                        raise
        except (FileSystemError, OSError) as exc:
            logging.getLogger(__name__).warning("Could not finish collecting snapshot pages for %s: %s", self.head, exc)

    async def sweep(self):
        async with self.writer:
            if self.version == await self.current_version():
                await self._collect()

    async def current_version(self):
        async with self.fs.files(scope=self.scope) as files:
            info = await files.exists(self.head)
            return info.version if info else None

    async def clear(self):
        if self.version is not None:
            async with self.fs.files(scope=self.scope) as files:
                await files.unlink(self.head, version=self.version)
        self.version, self.buckets, self.manifest_pages = None, {}, set()
        await self._collect()
