"""Bounded, workspace-contained persistence for agent configuration and receipts."""

import errno
import json
import os
from pathlib import Path, PureWindowsPath
from stat import S_ISREG
from uuid import uuid4

from ...constants import DEFAULT_MAX_FILE_BYTES
from .file_sync import sync_directory, sync_file
from .file_version import stat_version


class WorkspaceFiles:
    """Atomically publish complete files; reject aliases and workspace escapes."""

    def __init__(self, workspace: Path, *, max_file_bytes=None):
        self.workspace = workspace.resolve()
        self.max_file_bytes = DEFAULT_MAX_FILE_BYTES if max_file_bytes is None else max_file_bytes
        if type(self.max_file_bytes) is not int or self.max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be a positive integer")

    def path(self, relative: str | Path) -> Path:
        """Resolve only workspace-relative paths without following symlinks."""
        raw = str(relative)
        value = Path(raw)
        if not raw or raw.startswith("~") or "\\" in raw or PureWindowsPath(raw).anchor or value.is_absolute():
            raise ValueError("agent runtime paths must be workspace-relative")
        if ".." in value.parts:
            raise ValueError("agent runtime paths must stay inside the workspace")
        return self.checked(self.workspace / value)

    def checked(self, path: Path) -> Path:
        """Validate internal absolute paths again at each filesystem boundary."""
        path = path.absolute()
        if path.resolve() != path or not path.is_relative_to(self.workspace):
            raise ValueError("agent runtime paths must stay inside the workspace without symlinks")
        return path

    def version(self, path: Path) -> tuple[int, ...] | None:
        """Read the current version of a workspace file, including atomic replacements."""
        try:
            return stat_version(self.checked(path).stat())
        except FileNotFoundError:
            return None

    def read(self, path: Path) -> str:
        """Read a complete regular UTF-8 file within the application byte limit."""
        path = self.checked(path)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(descriptor, "rb") as handle:
            if not S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("agent runtime state must be a regular file")
            data = handle.read(self.max_file_bytes + 1)
        if len(data) > self.max_file_bytes:
            raise ValueError("agent runtime file exceeds the byte limit")
        return data.decode("utf-8")

    def read_json(self, path: Path, default):
        """Only an absent file receives a default; corruption remains explicit."""
        try:
            return json.loads(self.read(path))
        except FileNotFoundError:
            return default

    def _mkdir(self, path):
        missing, parent = [], path
        while not parent.exists():
            missing.append(parent)
            parent = parent.parent
        path.mkdir(parents=True, exist_ok=True)
        self.checked(path)
        for directory in reversed(missing):
            sync_directory(directory.parent)

    def write(self, path: Path, content: str, *, create_only: bool = False) -> None:
        """Finish a bounded, atomic replacement before its caller acknowledges work."""
        path = self.checked(path)
        data = content.encode("utf-8")
        if len(data) > self.max_file_bytes:
            raise ValueError("agent runtime file exceeds the byte limit")
        self._mkdir(path.parent)
        self.checked(path)
        if path.exists():
            if not S_ISREG(path.stat().st_mode):
                raise ValueError("agent runtime state must be a regular file")
            if create_only:
                return
            with path.open("r+"):
                pass
        temporary = path.with_name(f".agent-{uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                os.chmod(temporary, 0o600)
                handle.write(data)
                handle.flush()
                sync_file(handle.fileno())
            if create_only:
                try:
                    try:
                        os.link(temporary, path)
                    except OSError as error:
                        if error.errno not in {errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}:
                            raise
                        # Object-backed mounts can support exclusive creation but not hard links.
                        self._create_exclusive(path, data)
                except FileExistsError:
                    return
            else:
                os.replace(temporary, path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _create_exclusive(path: Path, data: bytes) -> None:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            try:
                handle.write(data)
                handle.flush()
                sync_file(descriptor)
            except BaseException:
                if path.exists() and os.path.samestat(path.lstat(), os.fstat(descriptor)):
                    path.unlink()
                raise

    def remove(self, path: Path) -> None:
        """Remove a workspace file and sync its parent directory."""
        path = self.checked(path)
        path.unlink()
        sync_directory(path.parent)

    def write_json(self, path: Path, value) -> None:
        """Keep user-owned configuration readable without private database state."""
        self.write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    def write_jsonl(self, path: Path, values) -> None:
        """Replace a bounded reference view only when its contents changed."""
        content = "".join(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n" for value in values)
        try:
            if self.read(path) == content:
                return
        except FileNotFoundError:
            pass
        self.write(path, content)

    def iter_jsonl(self, path: Path, *, incomplete_ok=False):
        """Stream an unbounded session history while bounding each complete record."""
        path = self.checked(path)
        try:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return
        with os.fdopen(descriptor, "rb") as handle:
            if not S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("session history must be a regular file")
            while line := handle.readline(DEFAULT_MAX_FILE_BYTES + 1):
                if len(line) > DEFAULT_MAX_FILE_BYTES:
                    raise ValueError("JSONL contains an oversized record")
                if not line.endswith(b"\n"):
                    if incomplete_ok:
                        return
                    raise ValueError("JSONL contains an incomplete record")
                yield json.loads(line)

    def append_jsonl(self, path: Path, value) -> None:
        """Publish one session reference durably without rewriting retained history."""
        path = self.checked(path)
        data = (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        if len(data) > DEFAULT_MAX_FILE_BYTES:
            raise ValueError("session record exceeds the byte limit")
        self._mkdir(path.parent)
        self.checked(path)
        flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "ab+") as handle:
            if not S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("session history must be a regular file")
            size = self._truncate_jsonl_tail(handle)
            try:
                handle.write(data)
                handle.flush()
                sync_file(handle.fileno())
                sync_directory(path.parent)
            except BaseException:
                handle.truncate(size)
                handle.flush()
                sync_file(handle.fileno())
                raise

    def recover_jsonl_tail(self, path: Path) -> None:
        """Remove an interrupted last write before rolling an active segment."""
        path = self.checked(path)
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb+") as handle:
            if not S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("session history must be a regular file")
            size = handle.seek(0, os.SEEK_END)
            if self._truncate_jsonl_tail(handle) != size:
                handle.flush()
                sync_file(handle.fileno())

    @staticmethod
    def _truncate_jsonl_tail(handle) -> int:
        size = handle.seek(0, os.SEEK_END)
        if not size:
            return size
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return size
        handle.seek(max(0, size - DEFAULT_MAX_FILE_BYTES))
        tail = handle.read()
        newline = tail.rfind(b"\n")
        if newline == -1 and size > len(tail):
            raise ValueError("JSONL contains an oversized incomplete record")
        size -= len(tail) - newline - 1
        handle.truncate(size)
        return size
