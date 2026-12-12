"""Share immutable source bytes across independently scheduled file indexes."""

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from sys import getsizeof
from weakref import WeakValueDictionary

from ...schema.file_front_matter import FileFrontMatter
from ...utils.encoding import detect
from .markdown import frontmatter, split_frontmatter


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

    @classmethod
    def parse(cls, blob):
        text = decode(blob)
        header, body = split_frontmatter(text)
        fields, body = frontmatter(text, parts=(header, body))
        lines = text.count("\n") + bool(text and not text.endswith("\n"))
        if header is not None:
            body = body.partition("\n")[2]
        offset = text.count("\n", 0, len(text) - len(body)) if body else lines
        return cls(
            blob.version,
            blob.mtime,
            fields,
            body,
            offset,
            lines,
            getsizeof(body) + (len(header.encode()) if header else 0),
        )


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

    async def read(self, files, path, known_version=None):
        # Check the caller's scope and the live source version on every lookup.
        version = (await files.stat(path)).version
        if version is None:
            return await asyncio.to_thread(SourceDocument.parse, await files.read_blob(path))
        if version == known_version:
            return None
        key = str(path), version
        async with self.locks.setdefault(key, asyncio.Lock()):
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            blob = await files.read_blob(path)
            document = await asyncio.to_thread(SourceDocument.parse, blob)
            size = document.size
            if blob.version == version and size <= self.byte_limit:
                while self.cache and (self.size + size > self.byte_limit or len(self.cache) >= 4096):
                    self.size -= self.cache.popitem(last=False)[1].size
                self.cache[key] = document
                self.size += size
            return document
