"""Detect byte order marks and legacy text encodings."""

import codecs

from reme.core.schema.file_system_error import FileSystemError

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
