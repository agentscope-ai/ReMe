"""Check the installed wheel and the Python interface to the native engine."""

import asyncio
import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata, resources
from pathlib import Path
from threading import Event

import pytest
import reme_engine as engine
from reme_engine import (
    RemeEngineError,
    RemeFileWatcher,
    RemeIndex,
    RemeIndexHit,
    RemeIndexStats,
    RemeJsonlWatcher,
    apply_patch,
    view_image_bytes,
)


def test_engine_distribution_includes_typing():
    reme_distribution = metadata.distribution("reme-engine")
    assert metadata.packages_distributions()["reme_engine"] == [reme_distribution.metadata["Name"]]
    assert reme_distribution.version == engine.__version__
    for reme_name in ["__init__.pyi", "py.typed"]:
        assert resources.files("reme_engine").joinpath(reme_name).is_file()


def compute(reme_engine, operation, configuration, input_bytes=b"", chunk=37, operation_limits=None):
    reme_output = bytearray()
    reme_events = []
    with reme_engine.open(operation, configuration, operation_limits) as reme_stream:

        def collect(reme_batch):
            while True:
                reme_output.extend(reme_batch.output)
                reme_events.extend(reme_batch.events)
                if not reme_batch.busy:
                    return reme_batch
                reme_batch = reme_stream.drain()

        reme_batch = collect(reme_stream.drain())
        reme_offset = 0
        while reme_offset < len(input_bytes) and not reme_batch.done:
            reme_batch = reme_stream.feed(input_bytes[reme_offset : reme_offset + chunk])
            assert reme_batch.consumed > 0 or reme_batch.busy or reme_batch.done
            reme_offset += reme_batch.consumed
            reme_batch = collect(reme_batch)
        reme_batch = collect(reme_stream.finish())
        assert reme_batch.done and reme_batch.stop_scope == "operation"
        return bytes(reme_output), tuple(reme_events), reme_batch.status


def test_handshake_semantic_names_and_read_only_results():
    reme_info = engine.engine_info()
    assert reme_info.package_version == engine.__version__
    assert isinstance(reme_info.supported_operations, tuple)
    assert len(set(reme_info.supported_operations)) == 21
    assert reme_info.supported_features == (
        "file_computation",
        "resolved_limits",
        "full_text_index",
        "file_watching",
        "search_only_matching",
        "jq_slurp",
    )
    with pytest.raises(AttributeError):
        reme_info.package_version = "changed"
    with engine.RemeEngine() as reme_engine:
        with reme_engine.open(operation="wc", configuration={}) as reme_stream:
            assert reme_stream.operation == "wc"
            reme_stream.feed(input_bytes=b"hello\nworld")
            reme_batch = reme_stream.finish()
            assert isinstance(reme_batch, engine.RemeBatch)
            assert isinstance(reme_batch.events[0], engine.RemeCountsEvent)
            assert (reme_batch.events[0].lines, reme_batch.events[0].words, reme_batch.events[0].bytes) == (1, 2, 11)
            assert reme_batch.output is reme_batch.output
            with pytest.raises(AttributeError):
                reme_batch.consumed = 9
            with pytest.raises(AttributeError):
                reme_batch.events[0].words = 99
        assert reme_engine.active_streams == reme_engine.allocated_bytes == 0


@pytest.mark.parametrize("count_only", [False, True])
def test_search_only_matching_counts_utf8_byte_positions(count_only):
    config = {"pattern": "a*", "only_matching": True, "count_only": count_only}
    with engine.RemeEngine() as instance:
        _, events, status = compute(instance, "search", config, "中文\n🍀".encode(), chunk=1)
    assert status == 0
    *matches, summary = events
    assert isinstance(summary, engine.RemeSearchFileEvent)
    assert (summary.selected_lines, summary.matched_parts) == (2, 11)
    expected = [] if count_only else [(1, "")] * 7 + [(2, "")] * 4
    assert [(event.line_number, event.text) for event in matches] == expected


def test_inverted_search_resumes_each_context_match_across_batches():
    config = {"pattern": "x", "only_matching": True, "invert": True, "context_before": 1, "context_after": 1}
    with engine.RemeEngine({"work_per_step": 2, "output_chunk_bytes": 64}) as instance:
        _, events, status = compute(instance, "search", config, b"xxxx\nhello\nxxx")
    assert status == 0
    *lines, summary = events
    assert [(event.line_number, event.text) for event in lines] == [(1, "x")] * 4 + [(2, "hello")] + [(3, "x")] * 3
    assert (summary.selected_lines, summary.matched_parts) == (1, 1)


def test_batch_validates_all_windows_before_consuming_and_empty_is_not_eof():
    with engine.RemeEngine({"input_chunk_bytes": 16}) as instance, instance.open("paste") as stream:
        for chunks in [(b"x",), (b"x", b"y" * 17)]:
            with pytest.raises(engine.RemeEngineError):
                stream.feed_inputs(chunks)
            assert stream.wants() == 0
        consumed, batch = stream.feed_inputs((b"", b"unused"))
        assert consumed == [0, 0] and not batch.busy and stream.wants() == 0
        consumed, batch = stream.feed_inputs((b"a\nb\n", b"c\nd\n"))
        assert consumed == [4, 4] and batch.output == b"a\tc\nb\td\n"


@pytest.mark.parametrize(
    "operation,configuration,limits,code",
    [
        ("unknown", {}, {}, "UNSUPPORTED_KIND"),
        ("wc", {"unexpected": True}, {}, "INVALID_CONFIG"),
        ("head", {}, {"max_output_bytes": True}, "INVALID_CONFIG"),
        ("head", {}, {"max_vm_stack": 9999}, "INVALID_CONFIG"),
        ("format", {"format": "%999999d"}, {}, "LIMIT_EXCEEDED"),
    ],
)
def test_typed_errors_and_failed_open_release_slots(operation, configuration, limits, code):
    with engine.RemeEngine() as reme_engine:
        with pytest.raises(engine.RemeEngineError) as reme_error:
            reme_engine.open(operation, configuration, limits)
        assert reme_error.value.code == code
        assert isinstance(reme_error.value.message, str)
        assert isinstance(reme_error.value.details, dict)
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_conversion_rejects_custom_values_cycles_and_nonfinite_numbers():
    class Unsupported:
        def __str__(self):
            raise AssertionError("must not invoke custom conversion")

    with engine.RemeEngine() as reme_engine:
        for reme_value in [Unsupported(), float("nan"), float("inf"), 1 << 100, "\ud800"]:
            with pytest.raises(engine.RemeEngineError):
                reme_engine.open("format", {"format": "%s", "arguments": [reme_value]})
        reme_cyclic = []
        reme_cyclic.append(reme_cyclic)
        with pytest.raises(engine.RemeEngineError):
            reme_engine.open("format", {"format": "%s", "arguments": reme_cyclic})
        with pytest.raises(TypeError):
            with reme_engine.open("digest", {}) as reme_stream:
                reme_stream.feed(bytearray(b"mutable"))
        assert reme_engine.allocated_bytes == 0


def test_byte_configuration_and_context_manager_cleanup_on_exception():
    with engine.RemeEngine() as reme_engine:
        assert compute(reme_engine, "tr", {"set1": b"a-z", "set2": b"A-Z"}, b"reme\n")[0] == b"REME\n"
        with pytest.raises(ValueError):
            with reme_engine.open("sort", {}) as reme_stream:
                reme_stream.feed(b"data\n")
                raise ValueError("host cancelled request")
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_independent_streams_share_engine_safely_across_threads():
    with engine.RemeEngine() as reme_engine:

        def calculate(reme_index):
            reme_input = f"ReMe:{reme_index}".encode() * 1000
            return (
                compute(reme_engine, "digest", {"algorithm": "sha256"}, reme_input)[0],
                hashlib.sha256(reme_input).hexdigest().encode(),
            )

        with ThreadPoolExecutor(max_workers=4) as reme_workers:
            for reme_output, reme_expected in reme_workers.map(calculate, range(16)):
                assert reme_output == reme_expected
        assert reme_engine.allocated_bytes == reme_engine.active_streams == 0


def test_real_extension_can_run_in_worker_while_event_loop_progresses():
    async def scenario():
        reme_started = Event()
        with engine.RemeEngine(engine_limits={"work_per_step": 2000000}) as reme_engine:

            def calculate():
                with reme_engine.open(
                    "awk", {"program": "BEGIN {for(i=0;i<50000;i++) sum+=i}"}, {"max_vm_steps": 2000000}
                ) as reme_stream:
                    reme_started.set()
                    reme_batch = reme_stream.drain()
                    while reme_batch.busy:
                        reme_batch = reme_stream.drain()
                    reme_stream.finish()

            reme_task = asyncio.create_task(asyncio.to_thread(calculate))
            reme_ticks = 0
            while not reme_task.done():
                await asyncio.sleep(0.001)
                if reme_started.is_set() and not reme_task.done():
                    reme_ticks += 1
            await reme_task
            assert reme_ticks > 0
            assert reme_engine.allocated_bytes == 0

    asyncio.run(scenario())


def test_native_results_and_document_replacement():
    with RemeIndex() as index:
        index.upsert("notes/a.md", b"apple apple\npear\napple")
        result = index.search("APPLE")
        assert isinstance(result, tuple)
        hit = result[0]
        assert isinstance(hit, RemeIndexHit)
        assert (hit.document, hit.lines, hit.lines_truncated) == ("notes/a.md", (1, 3), False)
        stats = index.stats()
        assert isinstance(stats, RemeIndexStats)
        assert (stats.documents, stats.terms, stats.tokens) == (1, 2, 4)
        for obj, name in [(hit, "score"), (stats, "documents")]:
            with pytest.raises(AttributeError):
                setattr(obj, name, 42)
        index.upsert("notes/a.md", "Rust 中文")
        assert index.search("apple") == ()
        assert index.search("Rust")[0].lines == (1,)
        assert index.delete("notes/a.md") is True
        assert index.delete("notes/a.md") is False
        assert index.stats().allocated_bytes == 0
    # Results are detached from the index lifecycle.
    assert hit.lines == (1, 3)
    with pytest.raises(RemeEngineError) as error:
        index.stats()
    assert error.value.code == "INVALID_STATE"
    index.close()


def test_export_and_import_work_with_python_owned_memory_storage():
    # This mapping stands for any custom Python read/write implementation.
    storage = {}
    with RemeIndex() as index:
        index.upsert("a.md", "ReMe Rust\nRust")
        expected = [(hit.document, hit.score, hit.lines) for hit in index.search("Rust ReMe")]
        data = index.export_bytes()
        assert type(data) is bytes
        storage["fulltext"] = data
    with RemeIndex() as restored:
        restored.upsert("obsolete", "old")
        restored.import_bytes(storage["fulltext"])
        assert restored.stats().documents == 1
        assert [(hit.document, hit.score, hit.lines) for hit in restored.search("Rust ReMe")] == expected
        assert restored.export_bytes() == data
        with pytest.raises(RemeEngineError):
            restored.import_bytes(data[:-1])
        assert restored.export_bytes() == data
    with RemeIndex(lowercase=False) as incompatible:
        with pytest.raises(RemeEngineError) as error:
            incompatible.import_bytes(data)
        assert error.value.code == "INVALID_CONFIG"


def test_mutable_buffers_and_unbounded_iterators_are_rejected():
    with RemeIndex() as index:
        for content in [bytearray(b"text"), memoryview(b"text"), 12, None]:
            with pytest.raises(RemeEngineError):
                index.upsert("a", content)
        with pytest.raises(RemeEngineError):
            index.search("word", allowed_documents=iter(["a"]))
        with pytest.raises(TypeError):
            index.import_bytes(bytearray())


@pytest.mark.parametrize("sequence", [list, tuple])
def test_sequence_subclasses_cannot_replace_native_iteration(sequence):
    class NativeSequence(sequence):
        def __iter__(self):
            raise AssertionError("Python iterator must not be called")

        def __len__(self):
            raise AssertionError("Python length override must not be called")

    with RemeIndex(stopwords=NativeSequence(["the"])) as index:
        index.upsert("a", "apple the")
        assert index.search("the") == ()
        assert index.search("apple", allowed_documents=NativeSequence(["a"]))[0].document == "a"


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


# This narrow PNG exceeds the high-detail edge limit but fits at original detail.
PNG_4096X2 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAEAAAAAACCAIAAABX146FAAAAOUlEQVR4nO3OMQ0AAAgAICMY2eTOCJ56"
    "sBGAyGoAAAAAAAAAAAAAAOC5OB8AAAAAAAAAAAAAAACrAVViwuD93U5gAAAAAElFTkSuQmCC"
)


def patch(*lines):
    return "\n".join(("*** Begin Patch", *lines, "*** End Patch"))


def test_ordered_patch_keeps_context_bytes_and_file_mode(tmp_path):
    source = tmp_path / "note"
    source.write_bytes(b"start\r\n  keep  \r\nold\r\n*** marker\nend\n")
    mode = source.stat().st_mode
    result = apply_patch(
        tmp_path,
        patch(
            "*** Add File: extra",
            "+x",
            "*** Update File: note",
            "*** Move to: docs/note",
            "@@ start",
            " keep",
            "-old",
            "+new",
            " *** marker",
            "@@",
            " end",
            "+last",
            "*** End of File",
            "*** Delete File: extra",
        ),
    )
    assert result.replace("\\", "/").splitlines() == ["A extra", "M docs/note", "D extra"]
    moved = tmp_path / "docs" / "note"
    assert moved.read_bytes() == b"start\r\n  keep  \r\nnew\r\n*** marker\nend\nlast\r\n"
    assert moved.stat().st_mode == mode
    assert not source.exists()


def test_mixed_line_endings_including_bare_cr(tmp_path):
    file = tmp_path / "mixed"
    file.write_bytes(b"a\r\nb\rc\nd")
    apply_patch(tmp_path, patch("*** Update File: mixed", " a", " b", "-c", "+C", " d"))
    assert file.read_bytes() == b"a\r\nb\rC\r\nd\r\n"


@pytest.mark.parametrize("marker", ["@@", "@@ separate section", "*** Move to: somewhere"])
def test_marker_in_file_is_literal_context(tmp_path, marker):
    file = tmp_path / "note"
    file.write_text(f"old\n{marker}\nold\n")
    apply_patch(tmp_path, patch("*** Update File: note", f" {marker}", "-old", "+new"))
    assert file.read_text() == f"old\n{marker}\nnew\n"
    assert not (tmp_path / "somewhere").exists()


def test_move_onto_another_hard_link(tmp_path):
    source, target = tmp_path / "old", tmp_path / "new"
    source.write_text("first\n")
    target.hardlink_to(source)
    apply_patch(tmp_path, patch("*** Update File: old", "*** Move to: new", "-first", "+second"))
    assert not source.exists()
    assert target.read_text() == "second\n"


def test_move_through_directory_alias_keeps_the_installed_file(tmp_path):
    folder, alias = tmp_path / "docs", tmp_path / "alias"
    folder.mkdir()
    try:
        alias.symlink_to("docs", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    file = folder / "note"
    file.write_text("first\n")
    apply_patch(tmp_path, patch("*** Update File: docs/note", "*** Move to: alias/note", "-first", "+second"))
    assert file.read_text() == "second\n"


def test_patch_failure_reports_what_committed(tmp_path):
    with pytest.raises(OSError, match="(?s)missing.*A saved"):
        apply_patch(tmp_path, patch("*** Add File: saved", "+good", "*** Update File: missing", "-old", "+new"))
    assert (tmp_path / "saved").read_bytes() == b"good\n"
    with pytest.raises(OSError):
        apply_patch(tmp_path, patch("*** Update File: saved", "@@", "-missing", "+wrong"))
    assert (tmp_path / "saved").read_bytes() == b"good\n"


def test_patch_stays_in_workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"unchanged")
    with pytest.raises(OSError):
        apply_patch(root, patch("*** Add File: ../outside", "+changed"))
    try:
        (root / "link").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(OSError):
        apply_patch(root, patch("*** Add File: link/outside", "+changed"))
    assert outside.read_bytes() == b"unchanged"


def test_preview_binding_forwards_detail():
    high = view_image_bytes(PNG_4096X2, detail="high")
    original = view_image_bytes(PNG_4096X2, detail="original")
    assert (high.width, high.height) == (2048, 1)
    assert (original.width, original.height) == (4096, 2)
    assert original.image_url == "data:image/png;base64," + base64.b64encode(PNG_4096X2).decode()


def test_invalid_image_and_detail():
    with pytest.raises(OSError):
        view_image_bytes(b"not an image")
    with pytest.raises(ValueError, match="detail"):
        view_image_bytes(PNG_4096X2, detail="tiny")
