"""Explicit BOM handling and incremental UTF-8 views of authorized byte streams."""

import codecs
from dataclasses import dataclass

from ....schema.file_system import FileSystemError

BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)


def detect(data):
    for bom, encoding in BOMS:
        if data.startswith(bom):
            return encoding, bom
    try:
        data.decode("utf-8")
        return "utf-8", b""
    except UnicodeDecodeError:
        from charset_normalizer import from_bytes

        match = from_bytes(data).best()
        if match is None:
            raise FileSystemError("invalid_encoding", "cannot decode file content")
        return match.encoding, b""


@dataclass(frozen=True)
class TextSnapshot:
    text: str
    encoding: str
    bom: bytes
    version: str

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


async def utf8(source, *, metadata=None):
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


async def bytes_source(data):
    for offset in range(0, len(data), 65536):
        yield data[offset : offset + 65536]
