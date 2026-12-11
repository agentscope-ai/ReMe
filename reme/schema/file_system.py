"""File-system primitives and receipts, independent of a storage backend."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

ByteSource = bytes | AsyncIterator[bytes]


class FileSystemError(Exception):
    """A classified operation failure; messages contain logical paths only."""

    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details

    def as_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass(frozen=True)
class FileInfo:
    path: str
    kind: Literal["file", "directory", "symlink", "special"]
    size: int | None
    mtime: datetime | None
    version: str | None
    atime: datetime | None = None
    allocated_bytes: int | None = None
    file_id: str | None = None


@dataclass(frozen=True)
class WriteCondition:
    kind: Literal["any", "missing", "version"] = "any"
    version: str | None = None

    def __post_init__(self):
        if self.kind not in {"any", "missing", "version"}:
            raise ValueError("unknown write condition")
        if (self.kind == "version") != (self.version is not None):
            raise ValueError("only a version condition takes a version token")


@dataclass(frozen=True)
class FileSystemCapabilities:
    exclusive_create: bool = False
    atomic_replace: bool = False
    atomic_rename: bool = False
    version_check: Literal["none", "optimistic", "atomic"] = "none"
    native_directories: bool = False
    set_times: bool = False
    allocated_size: bool = False


@dataclass(frozen=True)
class MutationReceipt:
    changed_paths: tuple[str, ...]
    version: str | None = None
    atomic: bool = False
