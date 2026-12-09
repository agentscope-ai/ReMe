"""Shared file-version checks used by file readers and index updates."""

import os
from pathlib import Path


class FileChangedError(RuntimeError):
    """Raised when the source file no longer matches a recorded version."""


def stat_version(stat: os.stat_result) -> tuple[int, ...]:
    """Identify the file and changes to its contents or metadata."""
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def check_file_version(path: Path, before: os.stat_result, after: os.stat_result) -> None:
    """Raise when the source file's identity or content metadata changed."""
    if stat_version(before) != stat_version(after):
        raise FileChangedError(f"File changed: {path}")
