"""Immutable logical and backend paths; URI decoding happens only at this boundary."""

import ntpath
import re
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated
from urllib.parse import quote, unquote

from pydantic import BeforeValidator, PlainSerializer, WithJsonSchema

from reme.schema.file_system_error import FileSystemError

BAD_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")
MAX_URI_BYTES = 4096


def is_windows_reserved(name: str) -> bool:
    """Check a single path component on every host, including Python 3.11 and 3.12."""
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(name)
    return PureWindowsPath(name).is_reserved()


def validate_parts(parts):
    if not isinstance(parts, tuple) or any(
        not isinstance(part, str)
        or not part
        or part in (".", "..")
        or any(char in "/\\" or ord(char) < 32 or ord(char) == 127 for char in part)
        for part in parts
    ):
        raise FileSystemError("invalid_path", "invalid path component")
    try:
        for part in parts:
            part.encode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise FileSystemError("invalid_path", "path must be valid UTF-8") from exc


def decode_part(raw):
    if BAD_ESCAPE.search(raw):
        raise FileSystemError("invalid_path", "invalid percent escape")
    try:
        value = unquote(raw, encoding="utf-8", errors="strict")
    except UnicodeError as exc:
        raise FileSystemError("invalid_path", "path must be valid UTF-8") from exc
    validate_parts((value,))
    return value


@dataclass(frozen=True, order=True)
class BackendPath:
    parts: tuple[str, ...] = ()

    def __post_init__(self):
        validate_parts(self.parts)

    def __str__(self):
        return "/".join(self.parts) or "."

    @property
    def is_root(self):
        return not self.parts

    def child(self, name):
        return BackendPath((*self.parts, name))


@dataclass(frozen=True, order=True)
class RemePath:
    parts: tuple[str, ...] = ()

    def __post_init__(self):
        validate_parts(self.parts)
        if self.parts and (self.parts[0].startswith("~") or re.match(r"^[A-Za-z]:", self.parts[0])):
            raise FileSystemError("invalid_path", "expected a root-relative path")
        try:
            size = len(str(self).encode("utf-8"))
        except UnicodeError as exc:
            raise FileSystemError("invalid_path", "path must be valid UTF-8") from exc
        if size > MAX_URI_BYTES:
            raise FileSystemError("invalid_path", "URI exceeds 4096 bytes")

    @classmethod
    def from_relative(cls, path: str):
        """Build a URI from a decoded, root-relative path (e.g. a FileNode path)."""
        return cls(tuple(path.split("/")) if path else ())

    @classmethod
    def parse(cls, raw):
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, str) or not raw.startswith("remefs://"):
            raise FileSystemError("invalid_path", "expected remefs://<path>")
        try:
            size = len(raw.encode("utf-8", errors="strict"))
        except UnicodeError as exc:
            raise FileSystemError("invalid_path", "path must be valid UTF-8") from exc
        if size > MAX_URI_BYTES or any(ord(char) < 32 or ord(char) == 127 for char in raw):
            raise FileSystemError("invalid_path", "invalid URI length or control character")
        if any(char in raw for char in "\\?#"):
            raise FileSystemError("invalid_path", "URI cannot contain backslashes, query or fragment")
        tail = raw[9:]
        if not tail:
            return cls()
        if tail.startswith("/"):
            raise FileSystemError("invalid_path", "absolute paths are not allowed")
        return cls(tuple(decode_part(part) for part in tail.removesuffix("/").split("/")))

    def __str__(self):
        return "remefs://" + "/".join(quote(part, safe="-._~") for part in self.parts)

    @property
    def name(self):
        return self.parts[-1] if self.parts else ""

    @property
    def parent(self):
        return RemePath(self.parts[:-1])

    @property
    def is_root(self):
        return not self.parts

    @property
    def relative(self):
        return "/".join(self.parts)

    def child(self, name):
        return RemePath((*self.parts, name))

    def is_within(self, root):
        return self.parts[: len(root.parts)] == root.parts

    def relative_to(self, root):
        if not self.is_within(root):
            raise FileSystemError("invalid_path", "paths have no parent relationship")
        return self.parts[len(root.parts) :]

    def join(self, parts):
        return RemePath((*self.parts, *parts))


def validate_uri(value):
    try:
        return RemePath.parse(value)
    except FileSystemError as exc:
        raise ValueError(exc.message) from exc


RemeUri = Annotated[
    RemePath,
    BeforeValidator(validate_uri),
    PlainSerializer(str, return_type=str),
    WithJsonSchema(
        {
            "type": "string",
            "pattern": "^remefs://",
            "examples": ["remefs://project/a.md"],
        }
    ),
]


@dataclass(frozen=True)
class PathRestrictions:
    """Independent workspace limits. Only the selected storage can resolve their paths."""

    sources: tuple

    @classmethod
    def combine(cls, *owners):
        sources = []
        for owner in owners:
            paths = owner.get("_allowed_paths")
            if paths is not None and paths not in sources:
                sources.append(paths)
        if len(sources) < 2:
            return sources[0] if sources else None
        return cls(tuple(sources))


@dataclass(frozen=True)
class PathGrant:
    path: RemePath
    recursive: bool = True

    def __post_init__(self):
        object.__setattr__(self, "path", RemePath.parse(self.path))
        if not isinstance(self.recursive, bool):
            raise FileSystemError("invalid_scope", "grant recursive must be a boolean")

    def covers(self, path):
        return path == self.path or self.recursive and path.is_within(self.path)

    def intersection(self, other):
        if self.covers(other.path):
            return PathGrant(other.path, self.recursive and other.recursive)
        if other.covers(self.path):
            return PathGrant(self.path, self.recursive and other.recursive)
        return None


def workspace_relative(value, *, allow_root=False):
    if value == "." and allow_root:
        return value
    path = PurePosixPath(value)
    if (
        not value
        or value.startswith("~")
        or "\\" in value
        or PureWindowsPath(value).anchor
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != value
        or value == "."
    ):
        raise ValueError("Expected a normalized workspace-relative path")
    return value
