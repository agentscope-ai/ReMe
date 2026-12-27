"""Bounded text decoding, encoding-preserving snapshots, and input sources."""

import codecs
from contextlib import aclosing
from dataclasses import dataclass

from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.runtime.encoding import BOMS, detect

from .files import SMALL_FILE_COUNT, ScopedFileOps


async def bytes_source(data):
    for offset in range(0, len(data), 65536):
        yield data[offset : offset + 65536]


@dataclass
class FileBatch:
    """Complete, already authorized text files with a bounded aggregate input size."""

    entries: list[tuple[str, bytes]]


@dataclass(frozen=True)
class TextSnapshot:
    text: str
    encoding: str
    bom: bytes
    change_token: str | None

    def encode(self, text):
        try:
            return self.bom + text.encode(self.encoding)
        except UnicodeError as exc:
            raise FileSystemError("invalid_encoding", "replacement cannot use the original file encoding") from exc


async def snapshot(files, path):
    blob = await files.read_blob(path)
    data = blob.data
    encoding, bom = detect(data)
    try:
        text = data[len(bom) :].decode(encoding)
    except UnicodeError as exc:
        raise FileSystemError("invalid_encoding", f"invalid file encoding: {path}") from exc
    return TextSnapshot(text, encoding, bom, blob.change_token)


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


async def joined(paths, call, stdin, *, text=False, errors=None):
    for path in paths or ("-",):
        try:
            async with aclosing(source(path, call, stdin, text=text)) as chunks:
                async for chunk in chunks:
                    yield chunk
        except FileSystemError as exc:
            if errors is None:
                raise
            await errors.report(exc)


async def named(paths, call, stdin):
    for path in paths or ("-",):
        yield "-" if path == "-" else str(RemePath.parse(path)), source(path, call, stdin, text=True)


async def _prefixed(first, stream):
    if first is not None:
        yield first
    async for chunk in stream:
        yield chunk


async def _groups(candidates, batch):
    pending = []
    try:
        async for path, discovered in candidates:
            if path == "-":
                if pending:
                    yield pending
                    pending = []
                yield [(path, discovered)]
                continue
            pending.append((path, discovered))
            if not batch or len(pending) == SMALL_FILE_COUNT:
                yield pending
                pending = []
    except FileSystemError:
        if pending:
            yield pending
        raise
    if pending:
        yield pending


async def _decode_file(data, discovered):
    if data.isascii():
        return None if discovered and 0 in data[:4096] else data
    metadata = {}
    chunks = utf8(bytes_source(data), metadata=metadata, skip_binary=discovered)
    result = b"".join([chunk async for chunk in chunks])
    return None if metadata.get("binary") else result


async def text_files(candidates, call, stdin, *, batch, errors=None):
    """Preserve file boundaries, including empty files, and skip discovered binaries."""
    view = ScopedFileOps(call)
    async for group in _groups(candidates, batch):
        if group[0][0] == "-":
            yield "-", stdin
            continue
        while group:
            if batch:
                results = await view.read_small_files([path for path, _ in group])
                if results:
                    entries = []
                    try:
                        for (path, discovered), data in zip(group, results):
                            if isinstance(data, FileSystemError):
                                if errors is None:
                                    raise data
                                if entries:
                                    yield FileBatch(entries)
                                    entries = []
                                await errors.report(data)
                                continue
                            text = await _decode_file(data, discovered)
                            if text is not None:
                                entries.append((str(path), text))
                    except FileSystemError:
                        if entries:
                            yield FileBatch(entries)
                        raise
                    if entries:
                        yield FileBatch(entries)
                    group = group[len(results) :]
                    continue
            path, discovered = group.pop(0)
            metadata = {}
            try:
                async with aclosing(utf8(view.read_bytes(path), metadata=metadata, skip_binary=discovered)) as stream:
                    first = await anext(stream, None)
                    if not metadata.get("binary"):
                        yield str(path), _prefixed(first, stream)
            except FileSystemError as exc:
                if errors is None:
                    raise
                await errors.report(exc)


async def joined_files(paths, call, stdin, errors):
    async def candidates():
        for path in paths:
            yield path, False

    async with aclosing(text_files(candidates(), call, stdin, batch=True, errors=errors)) as files:
        async for item in files:
            if isinstance(item, FileBatch):
                yield b"".join(data for _, data in item.entries)
            else:
                _, stream = item
                async for chunk in stream:
                    yield chunk
