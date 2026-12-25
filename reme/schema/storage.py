"""Root-relative storage interface types."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from .file_path import BackendPath, RemePath

VersionCheck = Literal["none", "optimistic", "atomic"]
ByteSource = bytes | AsyncIterator[bytes]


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
    """A writable destination may be missing, but must be writable and distinct from a known source."""

    kind: Literal["any", "missing", "version", "writable"] = "any"
    version: str | None = None
    source_file_id: str | None = None

    def __post_init__(self):
        if self.kind not in {"any", "missing", "version", "writable"}:
            raise ValueError("unknown write condition")
        if (self.kind == "version") != (self.version is not None):
            raise ValueError("only a version condition takes a version token")
        if self.source_file_id is not None and self.kind != "writable":
            raise ValueError("only a writable condition takes a source file ID")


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
