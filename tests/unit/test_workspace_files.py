"""Create-only workspace writes on filesystems without hard links."""

import errno
from pathlib import Path

import pytest

from reme.utils import workspace_files
from reme.utils.workspace_files import WorkspaceFiles


def test_native_relative_path_and_untrusted_strings(tmp_path):
    files = WorkspaceFiles(tmp_path)
    assert files.path(Path("cc") / "session.json") == files.path("cc/session.json")
    for unsafe in (r"cc\session.json", "C:/outside.json", Path("..") / "outside.json", tmp_path / "absolute.json"):
        with pytest.raises(ValueError):
            files.path(unsafe)


def unsupported_link(*_args):
    """Model an object-backed writable volume."""
    raise OSError(errno.ENOTSUP, "Hard links are unavailable")


def test_create_only_without_hard_links_preserves_existing_memory(tmp_path, monkeypatch):
    """Publish initial memory and leave subsequent user edits intact."""
    monkeypatch.setattr(workspace_files.os, "link", unsupported_link)
    files = WorkspaceFiles(tmp_path)
    path = files.path("Remy/MEMORY.md")
    files.write(path, "initial", create_only=True)
    assert files.read(path) == "initial"
    path.write_text("user memory")
    files.write(path, "replacement", create_only=True)
    assert files.read(path) == "user memory"
    assert not list(path.parent.glob(".agent-*.tmp"))


def test_failed_exclusive_write_removes_partial_memory(tmp_path, monkeypatch):
    """A failed fallback cannot leave a partial file mistaken for initialized memory."""
    monkeypatch.setattr(workspace_files.os, "link", unsupported_link)
    sync = workspace_files.sync_file
    calls = 0

    def fail_second_sync(descriptor):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("volume disconnected")
        sync(descriptor)

    monkeypatch.setattr(workspace_files, "sync_file", fail_second_sync)
    files = WorkspaceFiles(tmp_path)
    path = files.path("MEMORY.md")
    with pytest.raises(OSError, match="disconnected"):
        files.write(path, "initial", create_only=True)
    assert not path.exists()
    assert not list(tmp_path.glob(".agent-*.tmp"))


def test_create_only_fallback_does_not_replace_a_concurrent_writer(tmp_path, monkeypatch):
    """Exclusive creation preserves a file published after the initial existence check."""
    files = WorkspaceFiles(tmp_path)
    path = files.path("MEMORY.md")

    def concurrent_link(*args):
        path.write_text("other writer")
        unsupported_link(*args)

    monkeypatch.setattr(workspace_files.os, "link", concurrent_link)
    files.write(path, "initial", create_only=True)
    assert files.read(path) == "other writer"
