"""Bounded text decoding, encoding-preserving snapshots, and input sources."""

import codecs
from contextlib import aclosing
from dataclasses import dataclass

from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError
from ....utils.encoding import BOMS, detect
from .files import ScopedFileOps


@dataclass(frozen=True)
class TextSnapshot:
    text: str
    encoding: str
    bom: bytes
    version: str | None

    def encode(self, text):
        try:
            return self.bom + text.encode(self.encoding)
        except UnicodeError as exc:
            raise FileSystemError("invalid_encoding", "replacement cannot use the original file encoding") from exc


async def snapshot(files, path):
    before = await files.stat(path)
    data = await files.collect(path)
    after = await files.stat(path)
    if before.version != after.version:
        raise FileSystemError("file_conflict", f"file changed while reading: {path}")
    encoding, bom = detect(data)
    try:
        text = data[len(bom) :].decode(encoding)
    except UnicodeError as exc:
        raise FileSystemError("invalid_encoding", f"invalid file encoding: {path}") from exc
    return TextSnapshot(text, encoding, bom, after.version)


class LegacyEncoding(Exception):
    """A BOM-less source requires the full-file encoding detector."""


async def append_text(files, path, content, previous, condition):
    """Validate Unicode incrementally and preserve the source bytes including its BOM."""
    tail = None

    async def combined():
        nonlocal tail
        async with aclosing(files.read_bytes(path)) as source:
            prefix = bytearray()
            async for chunk in source:
                prefix.extend(chunk)
                if len(prefix) >= 4:
                    break
            bom, encoding = next(((b, e) for b, e in BOMS if prefix.startswith(b)), (b"", "utf-8"))
            decoder = codecs.getincrementaldecoder(encoding)()
            try:
                decoder.decode(prefix[len(bom) :])
                yield bytes(prefix)
                async for chunk in source:
                    decoder.decode(chunk)
                    yield chunk
                decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                if not bom:
                    raise LegacyEncoding from exc
                raise FileSystemError("invalid_encoding", f"invalid file encoding: {path}") from exc
            tail = content.encode(encoding)
            yield tail

    try:
        if files.fs.storage.capabilities.native_append and previous.size is not None:
            async with aclosing(combined()) as chunks:
                async for _ in chunks:
                    pass
            size = previous.size + len(tail)
            if size > files.call.limits.max_file_bytes:
                raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
            files.call.consume("max_total_write_bytes", size)
            return await files.mutate(path, "append_bytes", tail, condition=condition)
        return await files.write_bytes(path, combined(), condition=condition)
    except LegacyEncoding:
        doc = await snapshot(files, path)
        if doc.version != previous.version:
            raise FileSystemError("file_conflict", f"file changed while appending: {path}")
        return await files.write_bytes(path, doc.encode(doc.text + content), condition=condition)


async def utf8(source, *, metadata=None, skip_binary=False):
    """Probe a bounded prefix, then preserve decoder state across byte chunks."""
    try:
        prefix = bytearray()
        async for chunk in source:
            prefix.extend(chunk)
            if len(prefix) >= 4096:
                break
        if not prefix:
            return
        # UTF-8 can end midway through a codepoint in the probe.
        encoding, bom = "utf-8", b""
        for marker, name in BOMS:
            if prefix.startswith(marker):
                encoding, bom = name, marker
                break
        else:
            if skip_binary and 0 in prefix[:4096]:
                if metadata is not None:
                    metadata["binary"] = True
                return
            try:
                codecs.getincrementaldecoder("utf-8")().decode(prefix, final=False)
            except UnicodeDecodeError:
                encoding, bom = detect(bytes(prefix))
        if metadata is not None:
            metadata["encoding"] = encoding
        decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
        first = decoder.decode(prefix[len(bom) :], final=False).encode("utf-8")
        if first:
            yield first
        async for chunk in source:
            result = decoder.decode(chunk, final=False).encode("utf-8")
            if result:
                yield result
        rest = decoder.decode(b"", final=True).encode("utf-8")
        if rest:
            yield rest
    except UnicodeError as exc:
        raise FileSystemError("invalid_encoding", "input is not valid text") from exc
    finally:
        if close := getattr(source, "aclose", None):
            await close()


async def source(path, call, stdin, *, text=False):
    if path == "-" and stdin is not None:
        async for chunk in stdin:
            yield chunk
    else:
        data = ScopedFileOps(call).read_bytes(path)
        async with aclosing(utf8(data) if text else data) as chunks:
            async for chunk in chunks:
                yield chunk


async def joined(paths, call, stdin, *, text=False):
    for path in paths or ("-",):
        async with aclosing(source(path, call, stdin, text=text)) as chunks:
            async for chunk in chunks:
                yield chunk


async def named(paths, call, stdin):
    for path in paths or ("-",):
        yield "-" if path == "-" else str(RemePath.parse(path)), source(path, call, stdin, text=True)
