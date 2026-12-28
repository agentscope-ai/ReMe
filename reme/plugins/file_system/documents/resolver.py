"""Resolve document paths without opening files or crossing the workspace root."""

import re
from posixpath import splitext
from urllib.parse import unquote

from reme.core.schema.file_path import RemePath, decode_part
from reme.core.schema.file_system_error import FileSystemError

_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def document_target(raw: str, source: str, *, wiki: bool) -> tuple[str, str | None, bool] | None:
    """Return the decoded path, optional fragment and whether this is a bare wiki name."""
    fragment = None
    if not wiki:
        raw, _, fragment = raw.partition("#")
        raw = raw.partition("?")[0]
    if not raw or raw.startswith(("/", "~")) or raw.endswith("/") or "\\" in raw:
        return None
    if raw.rsplit("/", 1)[-1] in {".", ".."}:
        return None
    try:
        short = False
        if raw.startswith("remefs://"):
            path = RemePath.parse(raw)
        elif _SCHEME.match(raw):
            return None
        else:
            short = wiki and "/" not in raw
            relative = not wiki or short or raw.startswith(("./", "../"))
            parts = list(RemePath.from_relative(source).parent.parts) if relative else []
            for part in raw.split("/"):
                if part == ".":
                    continue
                if part == "..":
                    if not parts:
                        return None
                    parts.pop()
                else:
                    parts.append(part if wiki else decode_part(part))
            path = RemePath(tuple(parts))
        suffix = splitext(path.name)[1]
        if not suffix:
            path = path.parent.child(path.name + ".md")
        elif suffix.lower() != ".md":
            return None
        return path.relative, unquote(fragment, errors="strict") if fragment else None, short
    except (FileSystemError, UnicodeError):
        return None
