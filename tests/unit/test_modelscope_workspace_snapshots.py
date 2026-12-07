"""Exercise backup and cold recovery on isolated filesystems."""

import json
import os
import shutil
from threading import Event

import pytest
import zstandard

from deploy import workspace_snapshots as snapshots


@pytest.fixture(name="store")
def fixture_store(tmp_path, monkeypatch):
    """Create the workspace independently of the remote writer."""
    monkeypatch.setattr(snapshots, "sleep", lambda _: None)
    storage = snapshots.DirectorySnapshotStore(tmp_path / "mount" / "snapshots", lambda _path: None)
    instance = snapshots.WorkspaceSnapshots(tmp_path / "local" / "workspace", storage)
    instance.restore()
    return instance


def test_fresh_restore_does_not_open_the_writer(store):
    """An empty container starts before the backup process publishes its first manifest."""
    store.workspace.rmdir()
    store.storage.root.parent.mkdir()
    (store.storage.root.parent / "other.md").write_text("outside the snapshot store")
    store.restore()
    assert store.workspace.is_dir()
    assert not list(store.workspace.iterdir())
    assert not store.storage.root.exists()
    store.sync()
    assert len(list((store.storage.root / "commits").iterdir())) == 1


def test_incremental_restore_preserves_rename_mtime_and_skips_symlinks(store, tmp_path):
    """Only changed objects are uploaded and the manifest selects paths and modes."""
    memory = store.workspace / "memory.md"
    memory.write_text("initial")
    (store.workspace / "fixed.txt").write_text("unchanged")
    (store.workspace / "external").symlink_to(tmp_path, target_is_directory=True)
    store.sync()
    first = {path.name for path in (store.storage.root / "objects").iterdir()}
    current = store.workspace / "current.md"
    memory.rename(current)
    os.utime(current, ns=(1750000000000000001,) * 2)
    current.chmod(0o640)
    store.sync()
    assert len({path.name for path in (store.storage.root / "objects").iterdir()} - first) == 1
    store.audit()
    versions = sorted((store.storage.root / "commits").iterdir())
    assert len(versions) == 2
    store.sync()
    assert sorted((store.storage.root / "commits").iterdir()) == versions
    shutil.rmtree(store.workspace)

    store.restore()
    assert not memory.exists()
    assert current.read_text() == "initial"
    assert current.stat().st_mtime_ns == 1750000000000000001
    assert current.stat().st_mode & 0o777 == 0o640
    assert (store.workspace / "fixed.txt").read_text() == "unchanged"
    assert not (store.workspace / "external").exists()


@pytest.mark.parametrize("where", ["objects", "commits"])
def test_interrupted_write_can_retry_without_losing_a_committed_snapshot(store, monkeypatch, where):
    """Cold recovery ignores incomplete commits and the next audit collects unreferenced data."""
    memory = store.workspace / "memory.md"
    memory.write_text("original")
    store.sync()
    memory.write_text("updated")
    upload = store.storage.upload

    def interrupted(files):
        for key, _ in files:
            if key.startswith(f"{where}/"):
                path = store.storage.root / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"partial")
                raise OSError("interrupted write")
        return upload(files)

    with monkeypatch.context() as failure:
        failure.setattr(store.storage, "upload", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            store.sync()
    assert memory.read_text() == "updated"
    shutil.rmtree(store.workspace)
    store.restore()
    assert memory.read_text() == "original"

    memory.write_text("retried")
    resumed = snapshots.WorkspaceSnapshots(store.workspace, store.storage)
    resumed.sync()
    resumed.audit()
    assert len(list((store.storage.root / "commits").iterdir())) == 2
    assert len(list((store.storage.root / "objects").iterdir())) == 2
    shutil.rmtree(store.workspace)
    resumed.restore()
    assert memory.read_text() == "retried"


def test_bad_object_does_not_evict_the_last_recoverable_version(store):
    """A warm writer reuses only audited data and republishes corrupt files from local bytes."""
    memory = store.workspace / "memory.md"
    memory.write_text("previous")
    store.sync()
    memory.write_text("new")
    store.sync()
    manifest = json.loads(max((store.storage.root / "commits").iterdir()).read_bytes())
    latest = manifest["files"]["memory.md"]["object"]
    ((store.storage.root / "objects") / latest).write_text("bad")
    (store.workspace / "notes.md").write_text("new local data")

    resumed = snapshots.WorkspaceSnapshots(store.workspace, store.storage)
    resumed.restore()
    assert memory.read_text() == "new"
    resumed.sync()
    resumed.audit()
    assert len(list((store.storage.root / "commits").iterdir())) == 2
    assert not ((store.storage.root / "objects") / latest).exists()
    shutil.rmtree(store.workspace)
    resumed.restore()
    assert memory.read_text() == "new"
    assert (store.workspace / "notes.md").read_text() == "new local data"


def test_active_file_does_not_block_unrelated_files(store, monkeypatch):
    """Defer a racing file and commit an independent edit in the same pass."""
    busy = store.workspace / "busy.log"
    busy.write_text("previous")
    store.sync()
    busy.write_text("queued update")
    notes = store.workspace / "notes.md"
    notes.write_text("saved")
    freeze = store._freeze  # pylint: disable=protected-access

    def race(relative, *args):
        if relative.name == busy.name:
            busy.write_text("changed during scan")
        return freeze(relative, *args)

    monkeypatch.setattr(store, "_freeze", race)
    store.sync()
    shutil.rmtree(store.workspace)
    store.restore()
    assert busy.read_text() == "previous"
    assert notes.read_text() == "saved"


def test_rewriting_the_same_size_and_mtime_still_updates_the_snapshot(store):
    """The local file identity also detects timestamp-preserving rewrites."""
    memory = store.workspace / "memory.md"
    memory.write_text("old")
    mtime = memory.stat().st_mtime_ns
    store.sync()
    memory.write_text("new")
    os.utime(memory, ns=(mtime, mtime))
    store.sync()
    shutil.rmtree(store.workspace)
    store.restore()
    assert memory.read_text() == "new"


def test_codex_history_uses_complete_records_and_archive_intent(store):
    """An unfinished JSONL tail and derived files stay out of the snapshot."""
    relative = ".codex/archived_sessions/rollout-session.jsonl"
    history = b'{"type":"session_meta","payload":{"id":"session"}}\n'
    rollout = store.workspace / relative
    rollout.parent.mkdir(parents=True)
    rollout.write_bytes(history + b'{"unfinished"')
    (store.workspace / ".codex/auth.json").write_text("credential")
    (store.workspace / ".codex/state.sqlite").write_bytes(b"derived index")
    store.sync()
    shutil.rmtree(store.workspace)
    store.restore()
    assert rollout.read_bytes() == history
    assert not (store.workspace / ".codex/auth.json").exists()
    assert not (store.workspace / ".codex/state.sqlite").exists()
    assert snapshots.restored_threads(store.workspace) == [("session", True, True)]
    active = store.workspace / ".codex/sessions" / rollout.name
    active.parent.mkdir()
    rollout.rename(active)
    assert snapshots.restored_threads(store.workspace) == [("session", False, True)]


def test_native_child_and_parent_are_committed_together(store):
    """A missing fork ancestor defers the history group while the rest of the workspace moves ahead."""
    home = store.workspace / ".codex/sessions"
    home.mkdir(parents=True)
    child = home / "rollout-child.jsonl"
    parent_data = '{"type":"session_meta","payload":{"id":"parent"}}\n'
    child_meta = {"id": "child", "history_base": {"thread_id": "parent", "end_byte_offset": len(parent_data)}}
    child.write_text(json.dumps({"type": "session_meta", "payload": child_meta}) + "\n")
    (store.workspace / "notes.md").write_text("saved")
    store.sync()
    manifest = json.loads(max((store.storage.root / "commits").iterdir()).read_bytes())
    assert set(manifest["files"]) == {"notes.md"}
    parent = home / "rollout-parent.jsonl"
    parent.write_text(parent_data)
    store.sync()
    manifest = json.loads(max((store.storage.root / "commits").iterdir()).read_bytes())
    assert set(manifest["files"]) == {
        "notes.md",
        ".codex/sessions/rollout-child.jsonl",
        ".codex/sessions/rollout-parent.jsonl",
    }


def test_cold_codex_rollout_survives_native_compression(store):
    """Codex can compress old rollout files in place and still recover their full history."""
    parent = store.workspace / ".codex/archived_sessions/rollout-parent.jsonl"
    parent.parent.mkdir(parents=True)
    history = b'{"type":"session_meta","payload":{"id":"parent"}}\n'
    parent.write_bytes(history)
    store.sync()
    compressed = parent.with_suffix(".jsonl.zst")
    compressed.write_bytes(zstandard.ZstdCompressor().compress(history))
    parent.unlink()
    store.sync()
    shutil.rmtree(store.workspace)
    store.restore()
    assert parent.read_bytes() == history
    assert snapshots.restored_threads(store.workspace) == [("parent", True, True)]


def test_writer_flushes_after_its_owner_stops(store):
    """The sync child always attempts one final pass on graceful shutdown."""
    pytest.importorskip("fcntl")
    (store.workspace / "notes.md").write_text("final")
    stop = Event()
    stop.set()
    snapshots.run_writer(store.workspace, store.storage, stop)
    shutil.rmtree(store.workspace)
    store.restore()
    assert (store.workspace / "notes.md").read_text() == "final"
