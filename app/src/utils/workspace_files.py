"""Bounded, workspace-contained persistence for agent configuration and session bindings."""

import errno
import os
import sys
from pathlib import Path, PureWindowsPath
from stat import S_ISREG
from uuid import uuid4

DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024


class WorkspaceFiles:
    """Atomically publish complete files; reject aliases and workspace escapes."""

    def __init__(self, workspace: Path, *, max_bytes: int = DEFAULT_MAX_FILE_BYTES):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        self.workspace = workspace.resolve()
        self.max_bytes = max_bytes

    def path(self, relative: str | Path) -> Path:
        """Resolve only workspace-relative paths without following symlinks."""
        raw = relative.as_posix() if isinstance(relative, Path) else relative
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

    def read(self, path: Path) -> str:
        """Read a complete regular UTF-8 file within the application byte limit."""
        path = self.checked(path)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(descriptor, "rb") as handle:
            if not S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("agent runtime state must be a regular file")
            data = handle.read(self.max_bytes + 1)
        if len(data) > self.max_bytes:
            raise ValueError(f"Agent runtime file exceeds {self.max_bytes} bytes")
        return data.decode("utf-8")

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
        if len(data) > self.max_bytes:
            raise ValueError(f"Agent runtime file exceeds {self.max_bytes} bytes")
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
        created = None
        try:
            with os.fdopen(descriptor, "wb") as handle:
                created = os.fstat(descriptor)
                handle.write(data)
                handle.flush()
                sync_file(descriptor)
        except BaseException:
            # Windows requires closing the handle before removing a partial file.
            if created is not None and path.exists() and os.path.samestat(path.lstat(), created):
                path.unlink(missing_ok=True)
            raise


def sync_file(fd: int) -> None:
    """Flush file contents through the device write cache where supported."""
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    else:
        os.fsync(fd)


def sync_directory(path: Path) -> None:
    """Persist directory entries after creation, replacement or removal."""
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
