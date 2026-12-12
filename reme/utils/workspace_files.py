"""Bounded, workspace-contained persistence for agent configuration and session bindings."""

import errno
import json
import os
import sys
from pathlib import Path, PureWindowsPath
from stat import S_ISREG
from uuid import uuid4

from ..constants import DEFAULT_MAX_FILE_BYTES


class WorkspaceFiles:
    """Atomically publish complete files; reject aliases and workspace escapes."""

    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()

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
            data = handle.read(DEFAULT_MAX_FILE_BYTES + 1)
        if len(data) > DEFAULT_MAX_FILE_BYTES:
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
        if len(data) > DEFAULT_MAX_FILE_BYTES:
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
