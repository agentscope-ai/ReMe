"""ModelScope's single writer publishes recoverable native history before acknowledging it."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import json
import shutil
from uuid import uuid4

import pytest

# pylint: disable=protected-access

pytest.importorskip("fcntl")
snapshots = import_module("deploy.modelscope.rollout_snapshots")


@pytest.fixture(name="store")
def isolated_store(tmp_path, monkeypatch):
    """Simulate the mount and local disk with two unrelated roots."""
    monkeypatch.setattr(snapshots, "sleep", lambda _: None)
    snapshot = snapshots.RolloutSnapshots(tmp_path / "local/codex", tmp_path / "workspace/metadata/codex-snapshots")
    snapshot.start()
    try:
        yield snapshot
    finally:
        snapshot.close()


def record(path, kind, payload):
    """Append one native JSON line."""
    with path.open("ab") as stream:
        stream.write(json.dumps({"type": kind, "payload": payload}).encode() + b"\n")


def thread(store, *, parent=None):
    """Return a fresh thread ID and rollout path."""
    identifier = str(uuid4())
    path = store.home / "sessions/2026/12/04" / f"rollout-date-{identifier}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"id": identifier}
    if parent:
        meta["history_base"] = parent
    record(path, "session_meta", meta)
    return identifier, path


def cold_boot(store):
    """Simulate a container rebuild with an empty local volume."""
    store.close()
    shutil.rmtree(store.home)
    if store.start():
        store.finish_restore()


def test_concurrent_turn_and_reminder_restore_once(store):
    """Serialize independent writers and reuse an already confirmed receipt."""
    first, first_path = thread(store)
    other, other_path = thread(store)
    record(first_path, "event_msg", {"type": "task_complete", "turn_id": "turn"})
    record(other_path, "response_item", {"type": "message", "id": f"reme-proactive:{other}:idle::reminder"})
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(store.confirm, first_path, first, turn_id="turn")
        b = pool.submit(store.confirm, other_path, other, message_id="reminder")
        a.result()
        b.result()
    versions = list(store.commits.glob("*.json"))
    store.confirm(other_path, other, message_id="reminder")
    assert versions == list(store.commits.glob("*.json"))
    expected = first_path.read_bytes(), other_path.read_bytes()
    cold_boot(store)
    assert (first_path.read_bytes(), other_path.read_bytes()) == expected


def test_fork_captures_archived_parent_and_validates_boundary(store):
    """Restore the immutable prefix referenced by a persistent fork."""
    parent, path = thread(store)
    archived = store.home / "archived_sessions" / path.name
    archived.parent.mkdir()
    path.rename(archived)
    base = {"thread_id": parent, "end_byte_offset": archived.stat().st_size}
    child, child_path = thread(store, parent=base)
    store.confirm(child_path, child)
    cold_boot(store)
    assert archived.exists() and child_path.exists()
    invalid, invalid_path = thread(store, parent={**base, "end_byte_offset": 1})
    with pytest.raises(ValueError, match="inside a record"):
        store.confirm(invalid_path, invalid)


def test_native_reindex_restarts_from_snapshot_after_interruption(store):
    """Retry an interrupted native index rebuild before trusting a warm directory."""
    parent, path = thread(store)
    archive = store.home / "archived_sessions" / path.name
    archive.parent.mkdir()
    path.rename(archive)
    child, child_path = thread(store, parent={"thread_id": parent, "end_byte_offset": archive.stat().st_size})
    store.confirm(child_path, child)
    store.close()
    shutil.rmtree(store.home)
    pending = {(parent, True), (child, False)}
    assert set(store.start()) == pending
    archive.rename(path)
    store.close()
    assert set(store.start()) == pending
    assert archive.is_file() and not path.exists()
    store.finish_restore()
    store.close()
    assert store.start() == []


def test_incomplete_tail_and_missing_receipt_cannot_confirm(store):
    """Only complete, matching native records can be acknowledged."""
    identifier, path = thread(store)
    original = path.read_bytes()
    path.write_bytes(original + b'{"type"')
    with pytest.raises(snapshots._PendingHistory):
        store.confirm(path, identifier, message_id="later")
    store.confirm(path, identifier)
    cold_boot(store)
    assert path.read_bytes() == original
    path.write_bytes(original.replace(b"session_meta", b"invalid_meta"))
    with pytest.raises(ValueError):
        store.confirm(path, identifier)


@pytest.mark.parametrize("damaged", ["manifest", "object"])
def test_cold_restore_falls_back_after_interrupted_publish(store, damaged):
    """Recover the preceding complete version when the latest commit is damaged."""
    identifier, path = thread(store)
    original = path.read_bytes()
    store.confirm(path, identifier)
    record(path, "event_msg", {"type": "task_complete", "turn_id": "later"})
    store.confirm(path, identifier, turn_id="later")
    latest = max(store.commits.glob("*.json"))
    if damaged == "object":
        entry = store._manifest(latest)[identifier]
        latest = store.objects / entry["object"]
    latest.write_bytes(b"partial")
    cold_boot(store)
    assert path.read_bytes() == original
    record(path, "event_msg", {"type": "task_complete", "turn_id": "retry"})
    store.confirm(path, identifier, turn_id="retry")


def test_existing_child_directories_resume_the_published_generation(store, monkeypatch):
    """An inconsistent parent mkdir on ossfs must not initialize or replace history."""
    identifier, path = thread(store)
    store.confirm(path, identifier)
    expected = path.read_bytes()
    versions = sorted(store.commits.iterdir())
    directory_type = type(store.root)
    mkdir = directory_type.mkdir

    def mount_mkdir(directory, *args, **kwargs):
        if directory == store.root:
            return None
        return mkdir(directory, *args, **kwargs)

    monkeypatch.setattr(directory_type, "mkdir", mount_mkdir)
    cold_boot(store)
    assert path.read_bytes() == expected
    assert sorted(store.commits.iterdir()) == versions


def test_existing_store_with_invisible_commits_fails_closed(store):
    """A temporarily unavailable mount is not an empty installation."""
    store.close()
    store.commits.rename(store.root / "unavailable-commits")
    with pytest.raises((FileNotFoundError, ValueError)):
        store.start()


def test_reopening_warm_runtime_preserves_local_unconfirmed_work(store):
    """A warm restart keeps later local appends and excludes another writer."""
    identifier, path = thread(store)
    store.confirm(path, identifier)
    record(path, "event_msg", {"type": "task_complete", "turn_id": "pending"})
    store.close()
    store.start()
    store.confirm(path, identifier, turn_id="pending")
    competitor = snapshots.RolloutSnapshots(store.home, store.root)
    try:
        with pytest.raises(BlockingIOError):
            competitor.start()
    finally:
        competitor.close()


def test_warm_restart_discards_torn_local_tail(store):
    """A truncated JSON record must not be reopened for native append."""
    identifier, path = thread(store)
    store.confirm(path, identifier)
    confirmed = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(b'{"type":"response_item"')
    store.close()
    store.start()
    assert path.read_bytes() == confirmed


@pytest.mark.parametrize("torn_first", [True, False])
def test_warm_repair_preserves_other_threads_complete_appends(store, torn_first):
    """Repair one torn rollout without rolling other threads back to their checkpoints."""
    threads = sorted([thread(store), thread(store)])
    for identifier, path in threads:
        store.confirm(path, identifier)
    (_, torn), (healthy_id, healthy) = threads if torn_first else reversed(threads)
    confirmed = torn.read_bytes()
    with torn.open("ab") as stream:
        stream.write(b'{"type":')
    record(healthy, "event_msg", {"type": "task_complete", "turn_id": "later"})
    expected = healthy.read_bytes()
    store.close()
    assert store.start()
    assert torn.read_bytes() == confirmed
    assert healthy.read_bytes() == expected
    store.finish_restore()
    store.confirm(healthy, healthy_id, turn_id="later")
    cold_boot(store)
    assert healthy.read_bytes() == expected


def test_fork_receipt_is_limited_to_its_parent_prefix(store):
    """An inherited append is recoverable, but later parent messages never count."""
    parent, path = thread(store)
    record(path, "response_item", {"type": "message", "id": f"reme-proactive:{parent}:idle::inherited"})
    boundary = path.stat().st_size
    record(path, "response_item", {"type": "message", "id": f"reme-proactive:{parent}:idle::later"})
    child, child_path = thread(store, parent={"thread_id": parent, "end_byte_offset": boundary})
    store.confirm(child_path, child, message_id="inherited")
    with pytest.raises(snapshots._PendingHistory):
        store.confirm(child_path, child, message_id="later")


@pytest.mark.parametrize("directory", ["objects", "commits"])
def test_failed_write_retries_without_replacing_an_acknowledged_snapshot(store, monkeypatch, directory):
    """Skip an interrupted publication slot and commit the retry independently."""
    identifier, path = thread(store)
    store.confirm(path, identifier)
    record(path, "event_msg", {"type": "task_complete", "turn_id": "two"})
    write = snapshots._write

    def interrupt(target, data):
        if target.parent == store.root / directory:
            write(target, data[:5])
            raise OSError("simulated interrupted write")
        write(target, data)

    with monkeypatch.context() as patch:
        patch.setattr(snapshots, "_write", interrupt)
        with pytest.raises(OSError, match="interrupted write"):
            store.confirm(path, identifier, turn_id="two")
    store.confirm(path, identifier, turn_id="two")
    expected = path.read_bytes()
    cold_boot(store)
    assert path.read_bytes() == expected
