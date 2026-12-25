"""Root-relative storage interface types."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, TypeVar
from .file_path import BackendPath, RemePath
from .file_system_error import FileSystemError

VersionCheck = Literal["none", "optimistic", "atomic"]
ByteSource = bytes | AsyncIterator[bytes]
_Path = TypeVar("_Path", BackendPath, RemePath)


@dataclass(frozen=True)
class UnsupportedEntry:
    """One directory name that cannot be represented as a path."""

    name: str
    reason: str


def listed_child(parent: _Path, name: str | bytes) -> _Path | UnsupportedEntry:
    """Report a bad name without terminating the storage iterator."""
    if isinstance(name, bytes):
        name = name.decode("utf-8", "surrogateescape")
    try:
        return parent.child(name)
    except FileSystemError as exc:
        if exc.code != "invalid_path":
            raise
        return UnsupportedEntry(name, exc.message)


@dataclass(frozen=True)
class BackendFileInfo:
    path: BackendPath
    kind: Literal["file", "directory", "symlink", "special"]
    size: int | None
    mtime: datetime | None
    version: str | None
    atime: datetime | None = None
    allocated_bytes: int | None = None
    file_id: str | None = None


@dataclass(frozen=True)
class WriteCondition:
    """Shell writes can require write access in addition to an expected file version."""

    kind: Literal["any", "missing", "version"] = "any"
    version: str | None = None
    require_writable: bool = False
    source_file_id: str | None = None

    def __post_init__(self):
        if self.kind not in {"any", "missing", "version"}:
            raise ValueError("unknown write condition")
        if (self.kind == "version") != (self.version is not None):
            raise ValueError("only a version condition takes a version token")
        if self.source_file_id is not None and not self.require_writable:
            raise ValueError("copying a file requires a writable destination")


@dataclass(frozen=True)
class StorageOperations:
    coarse_file_versions: bool = False
    exclusive_create: bool = False
    atomic_replace: bool = False
    atomic_rename: bool = False
    version_check: VersionCheck = "none"
    allocated_size: bool = False
    unlink_version_check: VersionCheck = "none"
    time_version_check: VersionCheck = "none"
    supported: frozenset[str] = frozenset()

    @property
    def native_append(self):
        return "append_bytes" in self.supported


@dataclass(frozen=True)
class BackendMutationReceipt:
    changed_paths: tuple[BackendPath, ...]
    version: str | None = None
    atomic: bool = False


@dataclass(frozen=True)
class FileChange:
    kind: str
    paths: tuple[RemePath, ...]
    subtree: bool = False


MUTATION_KINDS = {
    "write_bytes": "content",
    "append_bytes": "content",
    "unlink": "remove",
    "rename": "move",
    "mkdir": "directory",
    "rmdir": "directory",
    "set_times": "metadata",
}
