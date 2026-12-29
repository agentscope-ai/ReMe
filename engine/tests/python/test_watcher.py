"""Check file notifications, JSONL checkpoints and reader progress."""

import json
from pathlib import Path

import pytest
from reme_engine import RemeEngineError, RemeFileWatcher, RemeJsonlWatcher


def test_file_watcher_baseline_scopes_and_lifecycle(tmp_path):
    source = tmp_path / "notes" / "a.md"
    source.parent.mkdir()
    source.write_bytes(b"one")
    with RemeFileWatcher(tmp_path, suffixes=("MD",), filenames=["a.md"]) as files:
        with pytest.raises(ValueError, match="baseline"):
            files.poll(files=["notes/a.md"])
        assert files.poll().changes == ()
        baseline = files.snapshot()
        assert list(baseline) == [Path("notes/a.md")]
        source.write_bytes(b"longer")
        (tmp_path / "a.md").touch()
        (tmp_path / "b.txt").touch()
        delta = files.poll(subtrees=["notes"])
        assert not delta.errors
        (update,) = delta.changes
        assert update.kind == "modified"
        assert update.path == Path("notes/a.md")
        assert update.before.size == 3 and update.after.size == 6
        assert update.before.identity == baseline[update.path].identity
        assert update.after.mtime_ns == source.stat().st_mtime_ns
        with pytest.raises(AttributeError):
            update.path = Path("other")
        (added,) = files.poll().changes
        assert added.kind == "added" and added.before is None
        source.unlink()
        (deleted,) = files.poll(files=[update.path]).changes
        assert deleted.kind == "deleted" and deleted.after is None
    files.close()
    with pytest.raises(RemeEngineError, match="closed"):
        files.poll()


def test_jsonl_close_is_idempotent_and_preserves_returned_chunks(tmp_path):
    source = tmp_path / "events.jsonl"
    source.write_bytes(b"1\n")
    watcher = RemeJsonlWatcher(tmp_path)
    (chunk,) = watcher.poll().chunks
    watcher.close()
    watcher.close()

    for operation in (watcher.checkpoint, watcher.poll):
        with pytest.raises(RemeEngineError) as error:
            operation()
        assert error.value.code == "INVALID_STATE"
    assert chunk.path == Path(source.name)
    assert chunk.data == b"1\n"


def test_partial_ack_and_resume_from_json_bytes(tmp_path):
    source = tmp_path / "rollout-1.jsonl"
    source.write_bytes(b'0\n"\xe4')
    with RemeJsonlWatcher(tmp_path, pattern="rollout-*.jsonl") as sessions:
        sessions.baseline()
        assert sessions.previous_record(source.name) == b"0\n"
        with source.open("ab") as handle:
            handle.write(b'\xb8\xad"\n2\n3')
        batch = sessions.poll(files=[source.name])
        assert not batch.errors and not batch.has_more
        (chunk,) = batch.chunks
        assert chunk.path == Path(source.name)
        assert chunk.data == '"中"\n2\n'.encode()
        assert (chunk.start, chunk.end, chunk.stamp.size) == (2, 10, 11)
        assert not chunk.reset
        with pytest.raises(ValueError, match="complete"):
            sessions.ack(batch, {source.name: 3})
        candidate = chunk.cursor_at(8)
        assert sessions.previous_record(chunk.path, candidate) == '"中"\n'.encode()
        state = sessions.candidate(batch, {chunk.path: 8})
        assert state != sessions.checkpoint()
        sessions.ack(batch, {chunk.path: 8})
        assert state == sessions.checkpoint()
        assert isinstance(state, bytes)
        assert json.loads(state)["files"][source.name] == json.loads(candidate)
    with RemeJsonlWatcher(tmp_path) as resumed:
        resumed.restore(state)
        batch = resumed.poll()
        assert batch.chunks[0].data == b"2\n"
        resumed.ack(batch)
        assert not resumed.poll().chunks
        with source.open("ab") as handle:
            handle.write(b"\n")
        assert resumed.poll().chunks[0].data == b"3\n"
        source.write_bytes(b"4\n")
        chunk = resumed.poll().chunks[0]
        assert chunk.reset and chunk.start == 0 and chunk.data == b"4\n"


def test_restore_files(tmp_path):
    watcher = RemeJsonlWatcher(tmp_path)
    assert tmp_path.samefile(watcher.root)
    watcher.restore_files(b"{}")


def test_errors_are_local_and_only_current_batch_can_be_acknowledged(tmp_path):
    (tmp_path / "large").write_bytes(b"12345\n")
    (tmp_path / "small").write_bytes(b"1\n")
    with RemeJsonlWatcher(tmp_path, limits={"max_record_bytes": 4}) as sessions:
        old = sessions.poll()
        batch = sessions.poll(files=[])
        assert batch.id != old.id
        (failure,) = batch.errors
        assert failure.path == Path("large") and "limit" in failure.message
        assert batch.chunks[0].path == Path("small")
        with pytest.raises(ValueError, match="stale"):
            sessions.ack(old)
        sessions.ack(batch)
        assert not sessions.poll().chunks


def test_reject_invalid_rules_paths_and_progress(tmp_path):
    with pytest.raises(ValueError):
        RemeFileWatcher(tmp_path, pattern="**/*.jsonl")
    with pytest.raises(ValueError):
        RemeJsonlWatcher(tmp_path, limits={"max_files": 0})
    with pytest.raises(RemeEngineError):
        RemeJsonlWatcher(tmp_path, limits={"unknown": 1})
    with RemeJsonlWatcher(tmp_path) as sessions:
        with pytest.raises(ValueError):
            sessions.poll(files=["../outside"])
        with pytest.raises(ValueError):
            sessions.poll(files=[], subtrees=[])
        for corrupt in (b"invalid", b"{", b""):
            with pytest.raises(ValueError):
                sessions.restore(corrupt)
        with pytest.raises(ValueError):
            sessions.restore(b'{"root":"elsewhere","files":{}}')


def test_restore_files_resumes_after_last_acknowledged_record(tmp_path):
    source = tmp_path / "events.jsonl"
    source.write_bytes(b"1\n2\n")
    with RemeJsonlWatcher(tmp_path) as watcher:
        assert isinstance(watcher.root, Path)
        batch = watcher.poll()
        watcher.ack(batch, {source.name: 2})
        files = json.loads(watcher.checkpoint())["files"]

    with RemeJsonlWatcher(tmp_path) as resumed:
        resumed.restore_files(json.dumps(files).encode())
        assert resumed.previous_record(source.name) == b"1\n"
        batch = resumed.poll()
        (chunk,) = batch.chunks
        assert (chunk.path, chunk.start, chunk.data) == (Path(source.name), 2, b"2\n")
        resumed.ack(batch)
        assert not resumed.poll().chunks
