"""Share immutable source bytes across independently scheduled file indexes."""

import asyncio
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from sys import getsizeof
from time import time
from weakref import WeakValueDictionary

from ...schema.file_front_matter import FileFrontMatter
from ...utils.encoding import detect
from .markdown import frontmatter, split_frontmatter

UNCHANGED = object()
STALE_SOURCE_ERRORS = frozenset({"not_found", "is_directory", "not_directory", "file_conflict"})


def decode(blob):
    encoding, bom = detect(blob.data)
    return blob.data[len(bom) :].decode(encoding)


@dataclass(frozen=True)
class SourceDocument:
    version: str | None
    mtime: datetime | None
    fields: FileFrontMatter
    body: str
    offset: int
    lines: int
    size: int
    body_hash: str
    header_hash: str
    pending_checksum: str | None

    @classmethod
    def parse(cls, blob, path=None, *, verify=False):
        text = decode(blob)
        header, body = split_frontmatter(text)
        fields, body = frontmatter(text, parts=(header, body), path=path)
        lines = text.count("\n") + bool(text and not text.endswith("\n"))
        if header is not None:
            body = body.partition("\n")[2]
        offset = text.count("\n", 0, len(text) - len(body)) if body else lines
        header_bytes = (header or "").encode()
        return cls(
            blob.version,
            blob.mtime,
            fields,
            body,
            offset,
            lines,
            getsizeof(body) + len(header_bytes),
            hashlib.sha256(body.encode()).hexdigest(),
            hashlib.sha256(header_bytes).hexdigest(),
            hashlib.sha256(blob.data).hexdigest() if verify else None,
        )


def matches_source(source, blob):
    return source.version == blob.version and (
        source.pending_checksum is None or hashlib.sha256(blob.data).hexdigest() == source.pending_checksum
    )


class SourceBatch:
    """Reuse one authorized inventory for the duration of a maintenance Job only."""

    def __init__(self, *, shared=False):
        self.versions = {}
        self.scanned = False
        self.started = time()
        self.identity = object()
        # Keep a bounded prefix alive across full scans in different index orders.
        # A rolling cache would evict these documents before the next Step reads them.
        self.documents = {} if shared else None
        self.remaining = 32 << 20

    async def inventory(self, scan):
        if not self.scanned:
            inventory = {info.path: info.version async for info in scan()}
            self.versions = inventory
            self.scanned = True
        return self.versions


class DocumentError(ValueError):
    """The file was read successfully but its contents could not be parsed."""


def _parse(blob, path, verify=False):
    try:
        return SourceDocument.parse(blob, path, verify=verify)
    except (ValueError, RecursionError, OverflowError) as exc:
        raise DocumentError(type(exc).__name__) from exc


class SourceReader:
    @classmethod
    def shared(cls, file_system):
        """Share source bytes only within the application and volume generation."""
        if file_system.app_context is None:
            return cls()
        metadata = file_system.app_context.metadata
        readers = metadata.setdefault("index.source_readers", WeakValueDictionary())
        key = id(file_system)
        reader = readers.get(key)
        if reader is None:
            reader = readers[key] = cls()
        return reader

    def __init__(self, byte_limit=16 << 20):
        self.byte_limit = byte_limit
        self.size = 0
        self.cache = OrderedDict()
        self.locks = WeakValueDictionary()
        self.generation = 0

    async def read(self, files, path, previous, *, batch):
        # A batch never crosses file systems, scopes, or committed changes.
        files.scope.require(path)
        if path not in batch.versions:
            batch.versions[path] = (await files.stat(path)).version
        version = batch.versions[path]
        if version is None:
            return await asyncio.to_thread(_parse, await files.read_blob(path), path)
        if previous and version == previous.version and previous.pending_checksum is None:
            return UNCHANGED
        documents = batch.documents
        # Never reuse a coarse timestamp across maintenance runs. Newly written
        # files are checked again once the server's timestamp tick has elapsed.
        coarse = files.fs.storage.coarse_file_versions
        key = str(path), version, batch.identity if coarse else None
        async with self.locks.setdefault(key, asyncio.Lock()):
            if documents is not None and path in documents:
                document = documents[path]
            elif key in self.cache:
                self.cache.move_to_end(key)
                document = self.cache[key]
            else:
                blob = await files.read_blob(path)
                verify = coarse and (blob.mtime is None or blob.mtime.timestamp() + 1 >= batch.started)
                document = await asyncio.to_thread(_parse, blob, path, verify)
                if blob.version == version and documents is not None:
                    cost = document.size + 1024  # Include a per-entry allowance for small documents.
                    if cost <= batch.remaining:
                        documents[path] = document
                        batch.remaining -= cost
                elif blob.version == version and document.size <= self.byte_limit:
                    while self.cache and (self.size + document.size > self.byte_limit or len(self.cache) >= 4096):
                        self.size -= self.cache.popitem(last=False)[1].size
                    self.cache[key] = document
                    self.size += document.size
        if previous and previous.version == document.version and previous.pending_checksum == document.pending_checksum:
            return UNCHANGED
        return document
