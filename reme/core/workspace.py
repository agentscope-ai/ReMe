"""Exclusive ownership of a ReMe workspace across processes."""

import errno
import os
import stat
from contextlib import contextmanager

from ..app import FlowError
from .constants import WORKSPACE_LOCK_FILE


def runtime_directories(paths):
    """Return runtime state directories physically located inside the workspace."""
    yield "tasks"
    for root in (paths.daemon.parent, paths.logs.parent):
        if root != paths.workspace and root.is_relative_to(paths.workspace):
            yield root.relative_to(paths.workspace).as_posix()


@contextmanager
def lock_workspace(root):
    """Let the OS release the lock on exit. Keep its inode for the next owner."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / WORKSPACE_LOCK_FILE
    if path.is_symlink():
        raise ValueError("Workspace lock cannot be a symbolic link")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as lock:
        fd = lock.fileno()
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular workspace lock file")
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise FlowError("busy", f"Workspace already in use: {root}") from exc
            raise
        yield
