"""Root-relative storage interface types."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from reme.core.schema.file_path import BackendPath, RemePath
from reme.core.schema.file_system_error import FileSystemError

CheckStrength = Literal["none", "optimistic", "atomic"]
ByteSource = bytes | AsyncIterator[bytes]
_Path = TypeVar("_Path", BackendPath, RemePath)


def content_token(size: int, digest: str) -> str:
    """Use only for full file contents when stat cannot supply a reliable token."""
    return f"sha256:{size}:{digest}"


def content_size(token: str | None) -> int | None:
    """Bound an optimistic verification read before it begins."""
    if token is None or not token.startswith("sha256:"):
        return None
    size, _, digest = token[7:].partition(":")
    if not size.isdecimal() or len(size) > 20 or len(digest) != 64:
        raise FileSystemError("file_conflict", "invalid content condition")
    return int(size)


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
class FileStat(Generic[_Path]):
    """An observation of one path. Only a reliable token may skip reading its contents."""

    path: _Path
    kind: Literal["file", "directory", "symlink", "special"]
    size: int | None = None
    mtime_ns: int | None = None
    change_token: str | None = None
    atime_ns: int | None = None
    allocated_bytes: int | None = None
    file_id: str | None = None
    ctime_ns: int | None = None
    btime_ns: int | None = None
    inode: int | None = None
    nlink: int | None = None
    mode: int | None = None
    uid: int | None = None
    gid: int | None = None

    def same_observation(self, other):
        """Detect changes during a read, ignoring access time updated by the read itself."""
        return all(
            getattr(self, field) == getattr(other, field)
            for field in ("kind", "file_id", "size", "mtime_ns", "ctime_ns", "change_token")
        )

    @property
    def needs_mode_restore(self):
        return self.uid is not None and self.mode is not None and self.mode & 0o777 != 0o600

    def replacement_mode(self, uid, gid):
        if self.mode is None or self.uid is None or self.uid != uid:
            return None
        # Never transfer special bits or grant access to a different group.
        return self.mode & (0o777 if self.gid is not None and self.gid == gid else 0o700)


@dataclass(frozen=True)
class WriteCondition:
    """A content guard and a permission check are independent."""

    kind: Literal["any", "missing", "match"] = "any"
    change_token: str | None = None
    require_writable: bool = False
    source_file_id: str | None = None

    @classmethod
    def match(cls, token, *, require_writable=False):
        if token is None:
            raise FileSystemError("unsupported_operation", "cannot verify the previous contents")
        return cls("match", token, require_writable=require_writable)

    def __post_init__(self):
        if self.kind not in {"any", "missing", "match"}:
            raise ValueError("unknown write condition")
        if (self.kind == "match") != (self.change_token is not None):
            raise ValueError("only match takes a change token")
        if self.source_file_id is not None and not self.require_writable:
            raise ValueError("copying a file requires a writable destination")


@dataclass(frozen=True)
class StorageOperations:
    exclusive_create: bool = False
    atomic_replace: bool = False
    atomic_rename: bool = False
    condition_check: CheckStrength = "none"
    allocated_size: bool = False
    supported: frozenset[str] = frozenset()

    @property
    def native_append(self):
        return "append_bytes" in self.supported


@dataclass(frozen=True)
class BackendMutationReceipt:
    changed_paths: tuple[BackendPath, ...]
    change_token: str | None = None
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
