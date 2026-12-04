"""Exercise backup and cold recovery on isolated filesystems."""

import hashlib
import json
import os
import shutil
from threading import Event

import pytest
import zstandard

from deploy.modelscope import workspace_snapshots as snapshots


@pytest.fixture(name="store")
def fixture_store(tmp_path, monkeypatch):
    """Create the workspace independently of the remote writer."""
    monkeypatch.setattr(snapshots, "sleep", lambda _: None)
    instance = snapshots.WorkspaceSnapshots(tmp_path / "local" / "workspace", tmp_path / "mount" / "snapshots")
    instance.restore()
    return instance


def test_fresh_restore_does_not_open_the_writer(store):
    """An empty container starts before the backup process publishes its first manifest."""
    assert store.workspace.is_dir()
    assert not store.root.exists()
    store.sync()
    assert len(list(store.commits.iterdir())) == 1


def test_legacy_workspace_and_codex_checkpoint_migrate_together(tmp_path, monkeypatch):
    """The first verified workspace snapshot contains legacy files and archived sessions."""
    monkeypatch.setattr(snapshots, "sleep", lambda _: None)
    legacy = tmp_path / "mount"
    checkpoints = legacy / "metadata" / "codex-snapshots"
    (checkpoints / "objects").mkdir(parents=True)
    (checkpoints / "commits").mkdir()
    (legacy / "memory.md").write_text("previous workspace")
    identifier = "12345678-1234-1234-1234-123456789abc"
    history = (json.dumps({"type": "session_meta", "payload": {"id": identifier}}) + "\n").encode()
    obj = f"{hashlib.sha256(history).hexdigest()}-{'0' * 32}"
    (checkpoints / "objects" / obj).write_bytes(history)
    relative = f"archived_sessions/rollout-2026-12-04-{identifier}.jsonl"
    files = {identifier: {"path": relative, "object": obj, "size": len(history)}}
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    envelope = {"files": files, "sha256": hashlib.sha256(canonical).hexdigest()}
    (checkpoints / "commits" / f"{1:020d}.json").write_text(json.dumps(envelope))
    (checkpoints / "commits" / f"{2:020d}.json").write_text("incomplete newer checkpoint")

    store = snapshots.WorkspaceSnapshots(tmp_path / "local" / "workspace", legacy / "workspace-snapshots")
    store.restore(legacy_root=legacy)
    assert (store.workspace / "memory.md").read_text() == "previous workspace"
    assert (store.workspace / ".codex" / relative).read_bytes() == history
    assert snapshots.restored_threads(store.workspace) == [(identifier, True, True)]
    assert not (store.workspace / "metadata" / "codex-snapshots").exists()

    shutil.rmtree(store.workspace)
    (legacy / "memory.md").write_text("legacy workspace is no longer active")
    store.restore(legacy_root=legacy)
    assert (store.workspace / "memory.md").read_text() == "previous workspace"
    assert snapshots.restored_threads(store.workspace) == [(identifier, True, True)]

    shutil.rmtree(store.workspace)
    newest = json.loads(max(store.commits.iterdir()).read_bytes())
    (store.objects / newest["files"]["memory.md"]["object"]).write_text("corrupted")
    with pytest.raises(ValueError, match="No valid ModelScope workspace snapshot"):
        store.restore(legacy_root=legacy)
    assert not store.workspace.exists()


def test_legacy_import_retries_an_incomplete_first_manifest(tmp_path, monkeypatch):
    """An interrupted migration leaves the original data available for the next cold launch."""
    monkeypatch.setattr(snapshots, "sleep", lambda _: None)
    legacy = tmp_path / "mount"
    legacy.mkdir()
    (legacy / "memory.md").write_text("previous workspace")
    store = snapshots.WorkspaceSnapshots(tmp_path / "local" / "workspace", legacy / "workspace-snapshots")
    write = snapshots._write  # pylint: disable=protected-access

    def interrupt_manifest(path, copy):
        if path.parent == store.commits:
            path.write_text("incomplete")
            raise OSError("interrupted migration")
        return write(path, copy)

    with monkeypatch.context() as failure:
        failure.setattr(snapshots, "_write", interrupt_manifest)
        with pytest.raises(OSError, match="interrupted migration"):
            store.restore(legacy_root=legacy)
    assert not store.workspace.exists()
    assert (legacy / "memory.md").read_text() == "previous workspace"
    store.restore(legacy_root=legacy)
    assert (store.workspace / "memory.md").read_text() == "previous workspace"


def test_incremental_restore_preserves_rename_mtime_and_skips_symlinks(store, tmp_path):
    """Only changed objects are uploaded and the manifest selects paths and modes."""
    memory = store.workspace / "memory.md"
    memory.write_text("initial")
    (store.workspace / "fixed.txt").write_text("unchanged")
    (store.workspace / "external").symlink_to(tmp_path, target_is_directory=True)
    store.sync()
    first = {path.name for path in store.objects.iterdir()}
    current = store.workspace / "current.md"
    memory.rename(current)
    os.utime(current, ns=(1750000000000000001,) * 2)
    current.chmod(0o640)
    store.sync()
    assert len({path.name for path in store.objects.iterdir()} - first) == 1
    store.audit()
    versions = sorted(store.commits.iterdir())
    assert len(versions) == 2
    store.sync()
    assert sorted(store.commits.iterdir()) == versions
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
    write = snapshots._write  # pylint: disable=protected-access

    def interrupted(path, copy):
        if path.parent.name == where:
            path.write_bytes(b"partial")
            raise OSError("interrupted write")
        return write(path, copy)

    with monkeypatch.context() as failure:
        failure.setattr(snapshots, "_write", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            store.sync()
    assert memory.read_text() == "updated"
    shutil.rmtree(store.workspace)
    store.restore()
    assert memory.read_text() == "original"

    memory.write_text("retried")
    resumed = snapshots.WorkspaceSnapshots(store.workspace, store.root)
    resumed.sync()
    resumed.audit()
    assert len(list(store.commits.iterdir())) == 2
    assert len(list(store.objects.iterdir())) == 2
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
    manifest = json.loads(max(store.commits.iterdir()).read_bytes())
    latest = manifest["files"]["memory.md"]["object"]
    (store.objects / latest).write_text("bad")
    (store.workspace / "notes.md").write_text("new local data")

    resumed = snapshots.WorkspaceSnapshots(store.workspace, store.root)
    resumed.restore()
    assert memory.read_text() == "new"
    resumed.sync()
    resumed.audit()
    assert len(list(store.commits.iterdir())) == 2
    assert not (store.objects / latest).exists()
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
    manifest = json.loads(max(store.commits.iterdir()).read_bytes())
    assert set(manifest["files"]) == {"notes.md"}
    parent = home / "rollout-parent.jsonl"
    parent.write_text(parent_data)
    store.sync()
    manifest = json.loads(max(store.commits.iterdir()).read_bytes())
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


def test_writer_flushes_after_its_owner_stops(store, monkeypatch):
    """The sync child always attempts one final pass on graceful shutdown."""
    pytest.importorskip("fcntl")
    monkeypatch.setattr(snapshots, "require_ossfs", lambda _path: None)
    (store.workspace / "notes.md").write_text("final")
    stop = Event()
    stop.set()
    snapshots.run_writer(store.workspace, store.root, stop)
    shutil.rmtree(store.workspace)
    store.restore()
    assert (store.workspace / "notes.md").read_text() == "final"
