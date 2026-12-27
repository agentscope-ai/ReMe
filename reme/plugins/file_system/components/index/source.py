"""Share immutable source bytes across independently scheduled file indexes."""

import asyncio
import hashlib
from dataclasses import dataclass
from sys import getsizeof

from reme.core.schema.file_system_error import FileSystemError, UnsupportedFileType
from reme.plugins.file_system.runtime.encoding import detect
from reme.plugins.file_system.schema.file_front_matter import FileFrontMatter

from ...documents.markdown import frontmatter, split_frontmatter

UNCHANGED = object()
_MISSING = object()


def is_stale_source(exc):
    return isinstance(exc, UnsupportedFileType) or exc.code in {
        "not_found",
        "is_directory",
        "not_directory",
        "file_conflict",
    }


def decode(blob):
    encoding, bom = detect(blob.data)
    return blob.data[len(bom) :].decode(encoding)


@dataclass(frozen=True)
class SourceDocument:
    change_token: str | None
    mtime_ns: int | None
    fields: FileFrontMatter
    body: str
    offset: int
    lines: int
    size: int
    body_hash: str
    header_hash: str
    content_hash: str
    byte_count: int

    @classmethod
    def parse(cls, blob, path=None):
        text = decode(blob)
        header, body = split_frontmatter(text)
        fields, body = frontmatter(text, parts=(header, body), path=path)
        lines = text.count("\n") + bool(text and not text.endswith("\n"))
        if header is not None:
            body = body.partition("\n")[2]
        offset = text.count("\n", 0, len(text) - len(body)) if body else lines
        header_bytes = (header or "").encode()
        return cls(
            blob.stat.change_token,
            blob.stat.mtime_ns,
            fields,
            body,
            offset,
            lines,
            getsizeof(body) + len(header_bytes),
            hashlib.sha256(body.encode()).hexdigest(),
            hashlib.sha256(header_bytes).hexdigest(),
            blob.content_hash,
            len(blob.data),
        )


def matches_source(source, blob):
    return source.content_hash == blob.content_hash


async def read_candidate(files, path, source, *, info=None):
    def replaced(stat):
        # A changed token can mean a touch. Only different sizes or types rule out equal bytes.
        return stat.kind != "file" or (stat.size is not None and stat.size != source.byte_count)

    if replaced(info or await files.stat(path)):
        return None
    try:
        return await files.read_blob(path)
    except FileSystemError as exc:
        # A replacement can explain a per-file overflow, never a shared budget failure.
        if exc.code == "limit_exceeded" and exc.details.get("limit") == "max_file_bytes":
            if replaced(await files.stat(path)):
                return None
        raise


class DocumentError(ValueError):
    """The file was read successfully but its contents could not be parsed."""


def _parse(blob, path):
    try:
        return SourceDocument.parse(blob, path)
    except (ValueError, RecursionError, OverflowError) as exc:
        raise DocumentError(type(exc).__name__) from exc


class SourceBatch:
    """One maintenance pass, scoped to one authorized view of one filesystem."""

    def __init__(self, *, shared=False):
        self.tokens = {}
        self.scanned = False
        self.documents = {}
        self.remaining = 32 << 20 if shared else 0

    async def inventory(self, scan):
        if not self.scanned:
            # Install only a complete listing. An interrupted scan proves no deletions.
            self.tokens = {info.path: info.change_token async for info in scan()}
            self.scanned = True
        return self.tokens

    def discard(self, path):
        self.documents.pop(path, None)
        if self.scanned:
            self.tokens.pop(path, None)
        else:
            self.tokens[path] = _MISSING

    async def read(self, files, path, previous):
        files.scope.require(path)
        if not self.scanned and path not in self.tokens:
            self.tokens[path] = (await files.stat(path)).change_token
        token = self.tokens.get(path, _MISSING)
        if token is _MISSING:
            return None
        if previous and token is not None and token == previous.change_token:
            return UNCHANGED

        document = self.documents.get(path)
        if document is None:
            blob = await files.read_blob(path)
            document = await asyncio.to_thread(_parse, blob, path)
            cost = document.size + 1024
            if cost <= self.remaining:
                self.documents[path] = document
                self.remaining -= cost
        if (
            previous
            and previous.content_hash == document.content_hash
            and previous.change_token == document.change_token
            and getattr(previous, "mtime_ns", document.mtime_ns) == document.mtime_ns
        ):
            return UNCHANGED
        return document
