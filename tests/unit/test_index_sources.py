"""Maintain all four indexes against the same workspace as ordinary Shell calls."""

import os
import time
from dataclasses import replace
from unittest.mock import Mock

import pytest
from native_cases import invoke, restart, storage_components

from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.runtime.files import ScopedFileOps

workspaces = pytest.mark.parametrize("storage_workspace", ["local", "sftp"], indirect=True)
A = "remefs://project/A/SUMMARY.md"
B = "remefs://project/B/SUMMARY.md"
KINDS = ("keyword_index", "tag_index", "file_graph", "context_index")


def indexes(app):
    return [app.loaded_component(kind) for kind in KINDS]


async def run(app, job, **kwargs):
    result = await invoke(app, job, **kwargs)
    assert result.success, result.answer
    return result.answer


def prepare_notes(project):
    a, b = project / "A/SUMMARY.md", project / "B/SUMMARY.md"
    for path in (a, b):
        path.parent.mkdir(parents=True)
    a.write_text("yesterday")
    b.write_text("blueberry")
    return a, b


def replace_with_link(path):
    path.unlink(missing_ok=True)
    try:
        path.symlink_to("../B/SUMMARY.md")
    except OSError as exc:
        pytest.skip(f"Cannot create a symlink: {exc}")


async def check_b(app):
    # A query must not silently reconcile and mask a broken refresh.
    app.scheduler = True
    for index in indexes(app):
        assert index.source_snapshot_valid and set(index.sources) == {B}
    assert await run(app, "search", query="blueberry") == f"{B}\n[1-1] blueberry"
    assert not await run(app, "search", query="yesterday")
    assert (await run(app, "search", tags=["old"]))["total_files"] == 0
    graph = await app.component("file_graph")
    assert [node.path for node in await graph.get_nodes()] == ["project/B/SUMMARY.md"]
    assert (await run(app, "list_context", type="project"))["project"]["items"] == [
        {"project_name": "B", "path": "remefs://project/B", "summary": "blueberry"}
    ]
    assert await run(app, "shell", cmd=f"cat {B}") == "blueberry"


async def check_rebuild(app):
    for index in indexes(app):
        await index.clear()
        await index.rebuild()
    await check_b(app)


@workspaces
@pytest.mark.parametrize("kind", KINDS)
async def test_corrupt_index_head_recovers_from_unchanged_source(storage_workspace, kind):
    start, project = storage_workspace
    note = project / "B/SUMMARY.md"
    note.parent.mkdir(parents=True)
    note.write_bytes(b"blueberry")
    async with start(workspace={"index_dir": "state/search/indexes"}) as app:
        await run(app, "reconcile_indexes")
        await check_b(app)
        index = app.graph.items[kind, "default"]
        head = project.parent.joinpath(*index.snapshot.head.parts)
        assert head.is_file()
        other_heads = {
            project.parent.joinpath(*other.snapshot.head.parts): project.parent.joinpath(
                *other.snapshot.head.parts
            ).read_bytes()
            for other in indexes(app)
            if other is not index
        }

    # Damage only the derived head while the service is stopped.
    head.write_bytes(b"invalid")
    async with start(workspace={"index_dir": "state/search/indexes"}) as app:
        assert not app.graph.items[kind, "default"].source_snapshot_valid
        await run(app, "reconcile_indexes")
        await check_b(app)
    assert note.read_bytes() == b"blueberry"
    assert head.stat().st_size == 32
    assert all(path.read_bytes() == contents for path, contents in other_heads.items())


@workspaces
async def test_nested_snapshot_directories_are_isolated(storage_workspace):
    start, project = storage_workspace
    prepare_notes(project)
    async with start(workspace={"index_dir": "state/search/indexes"}) as app:
        await run(app, "reconcile_indexes")
        keyword, tag, *_ = indexes(app)
        assert not keyword.snapshot.scope.allows("remefs://state/other", write=True)
        assert not keyword.snapshot.scope.allows(tag.snapshot.head, write=True)

    async with restart(app) as app:
        assert all(index.source_snapshot_valid and set(index.sources) == {A, B} for index in indexes(app))


@workspaces
async def test_link_never_becomes_a_source(storage_workspace, monkeypatch):
    start, project = storage_workspace
    a, b = prepare_notes(project)
    stat = ScopedFileOps.stat

    async def no_probe(self, path, **kwargs):
        assert str(path) != A, "a complete inventory already excluded the link"
        return await stat(self, path, **kwargs)

    replace_with_link(a)
    async with start() as app:
        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "stat", no_probe)
            await run(app, "reconcile_indexes")
        await check_b(app)
        for cmd in (f"cat {A}", "ls remefs://project/A"):
            rejected = await invoke(app, "shell", cmd=cmd)
            assert not rejected.success and rejected.metadata["reme_shell"]["error"]["code"] == "invalid_path"

        # Replace a queued regular file before refresh.
        a.unlink()
        await run(app, "shell", cmd=f"echo yesterday > {A}")
        await run(app, "refresh_indexes")
        assert all(A in index.sources for index in indexes(app))
        await run(app, "shell", cmd=f"echo updated > {A}")
        replace_with_link(a)
        assert not await run(app, "search", query="yesterday")
        await run(app, "refresh_indexes")
        await check_b(app)

        # Persist a tagged note and replace it while the service is stopped.
        a.unlink()
        a.write_text("---\nmemory_tags: [old]\n---\nyesterday")
        await run(app, "reconcile_indexes")
        assert all(A in index.sources for index in indexes(app))
        assert (await run(app, "search", tags=["old"]))["total_files"] == 1

    replace_with_link(a)
    async with restart(app) as app:
        monkeypatch.setattr(ScopedFileOps, "stat", no_probe)
        await run(app, "reconcile_indexes")
        await check_b(app)
        await check_rebuild(app)
    assert a.is_symlink() and b.read_text() == "blueberry"


@workspaces
async def test_link_replaces_note_between_stat_and_read(storage_workspace, monkeypatch):
    start, project = storage_workspace
    a, _ = prepare_notes(project)
    collect = ScopedFileOps.collect

    async def swap(self, path):
        if str(path) == A and not a.is_symlink():
            replace_with_link(a)
        return await collect(self, path)

    async with start() as app:
        monkeypatch.setattr(ScopedFileOps, "collect", swap)
        await run(app, "reconcile_indexes")
        assert a.is_symlink()
        await check_b(app)


@workspaces
async def test_uncertain_read_is_not_a_removal(storage_workspace, monkeypatch, subtests):
    start, project = storage_workspace
    a = project / "A/SUMMARY.md"
    a.parent.mkdir(parents=True)
    a.write_text("yesterday")
    async with start() as app:
        await run(app, "reconcile_indexes")
        for index in indexes(app):
            index.enqueue_path(RemePath.parse(A))
        stat = ScopedFileOps.stat

        async def fail(self, path, **kwargs):
            if str(path) == A:
                raise FileSystemError(code, "unconfirmed failure")
            return await stat(self, path, **kwargs)

        monkeypatch.setattr(ScopedFileOps, "stat", fail)
        # A failed refresh must keep both the record and the queued retry.
        for code in ("invalid_path", "permission_denied", "io_error", "limit_exceeded"):
            with subtests.test(code=code):
                result = await invoke(app, "refresh_indexes")
                assert not result.success and all(kind in result.metadata["error"]["message"] for kind in KINDS)
                assert all(A in index.sources for index in indexes(app))
        monkeypatch.setattr(ScopedFileOps, "stat", stat)
        a.write_text("updated")
        await run(app, "refresh_indexes")
        assert all(index.sources[A].byte_count == len("updated") for index in indexes(app))


@workspaces
@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX filenames")
async def test_unrepresentable_siblings_do_not_hide_notes(storage_workspace, monkeypatch):
    start, project = storage_workspace
    project.mkdir(parents=True)
    names = ["a\\bad.txt", "b\nsecond line.txt"]
    for name in names:
        (project / name).write_text("untouched")
    b = project / "B/SUMMARY.md"
    b.parent.mkdir()
    b.write_text("yesterday")
    root = "remefs://project"
    async with start() as app:
        fs = await app.component("file_system")
        log = Mock()
        monkeypatch.setattr(app, "logger", log)
        await run(app, "reconcile_indexes")
        assert all(B in index.sources for index in indexes(app))
        warnings = [call.args[0] for call in log.warning.call_args_list]
        assert warnings and all("\n" not in message for message in warnings)
        assert any("Skipped 2" in msg and root in msg and all(repr(n) in msg for n in names) for msg in warnings)

        # Both flags are required. Navigation grants cannot expose sibling names.
        async with fs.files(scope=CallScope([root])) as files:
            for options in ({}, {"maintenance": True}, {"skip_unsupported": True}):
                with pytest.raises(FileSystemError) as error:
                    _ = [info async for info in files.iterdir(root, **options)]
                assert error.value.code == "invalid_path"
        log.reset_mock()
        async with fs.files(scope=CallScope([B])) as files:
            items = [info async for info in files.iterdir(root, maintenance=True, skip_unsupported=True)]
            assert [info.path.name for info in items] == ["B"]
        log.warning.assert_not_called()
        for cmd in (f"ls {root}", f"cat {root}/a%5Cbad.txt", f"cat {root}/b%0Asecond%20line.txt"):
            rejected = await invoke(app, "shell", cmd=cmd)
            assert not rejected.success and rejected.metadata["reme_shell"]["error"]["code"] == "invalid_path"

        await run(app, "shell", cmd=f"printf blueberry > {B}")
        await run(app, "refresh_indexes")
        await check_b(app)
    async with restart(app) as app:
        await run(app, "reconcile_indexes")
        await check_b(app)
        await check_rebuild(app)
    assert all((project / name).read_text() == "untouched" for name in names)


@pytest.mark.skipif(os.name == "nt", reason="Requires directory descriptors")
async def test_long_encoded_uri_skips_only_that_branch(make_app, tmp_path, monkeypatch):
    project = tmp_path / "workspace/project"
    b = project / "B/SUMMARY.md"
    b.parent.mkdir(parents=True)
    b.write_text("blueberry")
    # Avoid platform limits on absolute paths. The eighth component crosses 4096 URI bytes.
    part = "中" * 64
    flags = os.O_DIRECTORY | os.O_RDONLY
    fd = os.open(project, flags)
    try:
        for _ in range(8):
            os.mkdir(part, dir_fd=fd)
            old, fd = fd, os.open(part, flags, dir_fd=fd)
            os.close(old)
    finally:
        os.close(fd)

    async with make_app() as app:
        fs = await app.component("file_system")
        log = Mock()
        monkeypatch.setattr(app, "logger", log)
        await run(app, "reconcile_indexes")
        await check_b(app)
        assert any("URI exceeds 4096 bytes" in call.args[0] for call in log.warning.call_args_list)
        parent = RemePath(("project",) + (part,) * 7)
        async with fs.files(scope=CallScope([parent])) as files:
            with pytest.raises(FileSystemError) as error:
                _ = [info async for info in files.iterdir(parent)]
            assert error.value.code == "invalid_path"


@workspaces
async def test_incomplete_listing_preserves_every_snapshot(storage_workspace, monkeypatch, subtests):
    start, project = storage_workspace
    a, _ = prepare_notes(project)
    async with start() as app:
        await run(app, "reconcile_indexes")
        tokens = [index.snapshot.change_token for index in indexes(app)]
        storage = (await app.component("file_system")).storage
        iterdir = storage.iterdir

        async def interrupted(path):
            if path.parts == ("project",):
                if code != "not_directory":
                    async for info in iterdir(path):
                        if info.path.parts[-1] == "B":
                            yield info
                raise FileSystemError(code, "directory read failed")
            async for info in iterdir(path):
                yield info

        a.unlink()
        with monkeypatch.context() as patch:
            patch.setattr(storage, "iterdir", interrupted)
            for code in ("io_error", "permission_denied", "invalid_path", "limit_exceeded", "not_directory"):
                with subtests.test(code=code):
                    result = await invoke(app, "reconcile_indexes")
                    assert not result.success and all(kind in result.metadata["error"]["message"] for kind in KINDS)
                    assert [index.snapshot.change_token for index in indexes(app)] == tokens
                    assert all(set(index.sources) == {A, B} for index in indexes(app))
        await run(app, "reconcile_indexes")
        await check_b(app)


async def test_oversized_replacement_does_not_take_a_keyword_slot(make_app, tmp_path, monkeypatch):
    project = tmp_path / "workspace/project"
    project.mkdir(parents=True)
    header = "---\nmemory_tags: [review]\n---\n"
    first = project / "large.md"
    limit = 8 << 20
    first.write_bytes((header + "blueberry blueberry blueberry\n").encode().ljust(limit))
    (project / "good.md").write_text(header + "fresh blueberry note")
    large = "remefs://project/large.md"
    good = "remefs://project/good.md"
    query = dict(query="blueberry", limit=1, context_lines=0)

    async def check_good(app):
        for tags in ([], ["review"]):
            assert await run(app, "search", **query, tags=tags) == f"{good}\n[4-4] fresh blueberry note"

    async with make_app() as app:
        app.scheduler = True
        await run(app, "reconcile_indexes")
        index = await app.component("keyword_index")
        assert await run(app, "search", **query, tags=["review"]) == f"{large}\n[4-4] blueberry blueberry blueberry\n"

        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"x" * (limit + 1))
        replacement.replace(first)
        collect = ScopedFileOps.collect

        async def no_stale_read(self, path):
            assert str(path) != large, "search must reject the old version before reading its replacement"
            return await collect(self, path)

        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "collect", no_stale_read)
            await check_good(app)
        await run(app, "refresh_indexes")
        assert index.document_ids == {good}
        await check_good(app)
        await index.clear()
        await index.rebuild()
        assert index.document_ids == {good}
        await check_good(app)
    async with restart(app) as app:
        app.scheduler = True
        await check_good(app)


@pytest.mark.parametrize("exhaust_budget", [False, True])
async def test_keyword_hit_replaced_during_read(make_app, tmp_path, monkeypatch, exhaust_budget):
    a, _ = prepare_notes(tmp_path / "workspace/project")
    a.write_text("blueberry blueberry")
    async with make_app() as app:
        app.scheduler = True
        await run(app, "reconcile_indexes")
        index = await app.component("keyword_index")
        collect = ScopedFileOps.collect

        async def swap(self, path):
            if str(path) == A:
                a.write_bytes(b"x" * (self.call.limits.max_file_bytes + 1))
            return await collect(self, path)

        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "collect", swap)
            if exhaust_budget:
                # The new file exceeds the per-file cap, but the total budget runs out first.
                fs = index.file_system
                patch.setattr(fs, "limits", fs.limits.model_copy(update={"max_total_read_bytes": 32}))
                with pytest.raises(FileSystemError) as error:
                    await index.search_passages("blueberry", 2, scope=index.source_scope, context_lines=0)
                assert error.value.code == "limit_exceeded"
                assert not index._pending
                return
            assert await run(app, "search", query="blueberry") == f"{B}\n[1-1] blueberry"
        await run(app, "refresh_indexes")
        assert index.document_ids == {B}


async def test_keyword_hit_preserves_read_errors(make_app, tmp_path, monkeypatch):
    prepare_notes(tmp_path / "workspace/project")
    async with make_app() as app:
        await run(app, "reconcile_indexes")
        index = await app.component("keyword_index")
        scope = index.source_scope
        (row,) = await index.ranked_files("blueberry", 1, scope=scope)
        with pytest.raises(FileSystemError) as error:
            await index._read_hit(row, CallScope([A]), 0, 100)
        assert error.value.code == "permission_denied"
        fs = index.file_system
        for name in ("max_file_bytes", "max_total_read_bytes"):
            with monkeypatch.context() as patch:
                patch.setattr(fs, "limits", fs.limits.model_copy(update={name: 4}))
                with pytest.raises(FileSystemError) as error:
                    await index.search_passages("blueberry", 1, scope=scope, context_lines=0)
                assert error.value.code == "limit_exceeded"
        assert not index._pending


async def test_record_indexes_verify_files_without_stat_tokens(make_app, tmp_path, monkeypatch):
    note, summary = prepare_notes(tmp_path / "workspace/project")
    note.write_text("---\nmemory_tags: [old]\n---\nyesterday")
    info = ScopedFileOps._info

    def without_token(self, *args, **kwargs):
        entry = info(self, *args, **kwargs)
        return replace(entry, change_token=None) if str(entry.path) in {A, B} else entry

    monkeypatch.setattr(ScopedFileOps, "_info", without_token)
    async with make_app() as app:
        app.scheduler = True
        _, tags, _, context = indexes(app)
        await tags.reconcile()
        await context.reconcile()
        assert (await run(app, "search", tags=["old"]))["total_files"] == 1
        assert (await run(app, "list_context", type="project"))["project"]["total"] == 1

        note.write_text("untagged")
        summary.write_text("updated")
        assert not (await run(app, "search", tags=["old"]))["total_files"]
        assert not (await run(app, "list_context", type="project"))["project"]["total"]
        await context.refresh()
        assert (await run(app, "list_context", type="project"))["project"]["items"][0]["summary"] == "updated"


async def test_combined_search_filters_mismatched_checksums_before_ranking(storage_workspace):
    start, project = storage_workspace
    stamp = int(time.time()) + 30

    def write(tag):
        note = project / "note.md"
        note.write_text(f"---\nmemory_tags: [{tag}]\n---\nblueberry")
        os.utime(note, (stamp, stamp))

    async with start() as app:
        app.scheduler = True
        keyword, tags, *_ = indexes(app)
        write("old")
        await run(app, "reconcile_indexes")
        write("new")
        await tags.reconcile()
        uri = "remefs://project/note.md"
        assert tags.sources[uri].change_token == keyword.sources[uri].change_token
        assert tags.sources[uri].content_hash != keyword.sources[uri].content_hash
        assert await tags.paths_for_tags(["new"]) == ["project/note.md"]

        result = await invoke(app, "search", query="blueberry", tags=["new"])
        assert result.success and result.metadata["counts"] == {"keyword": 0, "returned": 0}
        await keyword.reconcile()
        assert await run(app, "search", query="blueberry", tags=["new"])


async def test_indexes_recheck_same_size_and_mtime_on_sftp(storage_workspace):
    start, project = storage_workspace
    a, b = prepare_notes(project)
    stamp = 1700000000

    def write(tag, text):
        a.write_text(f"---\nmemory_tags: [{tag}]\n---\n[{tag}](../B/SUMMARY.md)")
        b.write_text(text)
        for path in (a, b):
            os.utime(path, (stamp, stamp))

    async def check_updated(app):
        app.scheduler = True
        assert not await run(app, "search", query="blueberry")
        assert await run(app, "search", query="cranberry") == f"{B}\n[1-1] cranberry"
        assert (await run(app, "search", tags=["new"]))["total_files"] == 1
        assert (await run(app, "list_context", type="project"))["project"]["items"][0]["summary"] == "cranberry"
        graph = indexes(app)[2]
        assert len(await graph.get_inlinks("project/B/SUMMARY.md")) == 1

    write("old", "blueberry")
    async with start() as app:
        app.scheduler = True
        await run(app, "reconcile_indexes")
        keyword, tags, graph, context = indexes(app)
        assert all(index.sources[B].change_token is None for index in (keyword, tags, graph, context))
        assert len(await graph.get_inlinks("project/B/SUMMARY.md")) == 1
        write("new", "cranberry")
        assert not await run(app, "search", query="blueberry")
        assert not (await run(app, "search", tags=["old"]))["total_files"]
        assert not (await run(app, "list_context", type="project"))["project"]["total"]
        assert not await graph.get_inlinks("project/B/SUMMARY.md")
        assert not await graph.get_outlinks("project/A/SUMMARY.md")
        assert not await graph.get_nodes()
        await run(app, "reconcile_indexes")
        await check_updated(app)
    async with restart(app) as app:
        await check_updated(app)
        for index in indexes(app):
            await index.clear()
            await index.rebuild()
        await check_updated(app)


@pytest.mark.parametrize(
    "storage_workspace, reread", [("local", False), ("sqlite", False), ("sftp", True)], indirect=["storage_workspace"]
)
async def test_shared_source_reads(storage_workspace, reread, monkeypatch):
    start, _ = storage_workspace
    original = ScopedFileOps.read_blob
    reads = []

    async def count(self, raw, **kwargs):
        blob = await original(self, raw, **kwargs)
        if str(raw) == B and blob is not None:
            reads.append(len(blob.data))
        return blob

    async with start() as app:
        app.scheduler = True
        await run(app, "shell", cmd=f"mkdir -p remefs://project/B && echo blueberry > {B}")
        monkeypatch.setattr(ScopedFileOps, "read_blob", count)
        await run(app, "reconcile_indexes")
        assert reads == [10]
        assert all(B in index.sources for index in indexes(app))
        reads.clear()
        await run(app, "reconcile_indexes")
        assert reads == ([10] if reread else [])


async def test_content_hashes_skip_oversized_replacements(storage_workspace):
    start, project = storage_workspace
    a, b = prepare_notes(project)
    note = project / "a.md"
    for path in (note, project / "b.md"):
        path.write_text("---\nmemory_tags: [shared]\n---\nblueberry", encoding="utf-8")
    stamp = int(time.time()) + 20
    for path in (a, b, note, project / "b.md"):
        os.utime(path, (stamp, stamp))
    async with start() as app:
        app.scheduler = True
        await run(app, "reconcile_indexes")
        _, tags, _, context = indexes(app)
        assert tags.sources["remefs://project/a.md"].content_hash and context.sources[A].content_hash
        assert (await run(app, "list_context", type="project"))["project"]["total"] == 2
        for path in (note, a):
            path.write_bytes(b"x" * (tags.file_system.limits.max_file_bytes + 1))
        assert (await run(app, "search", tags=["shared"]))["total_files"] == 1
        assert (await run(app, "list_tags"))["items"] == [("shared", 1)]
        (summary,) = (await run(app, "list_context", type="project"))["project"]["items"]
        assert summary["project_name"] == "B"


async def test_local_content_guard_without_precise_metadata(make_app, tmp_path, monkeypatch):
    from reme.plugins.file_system.schema import WriteCondition

    async with make_app() as app:
        app.scheduler = True
        fs = indexes(app)[0].file_system
        backend_info = fs.storage._info

        def without_token(*args, **kwargs):
            return replace(backend_info(*args, **kwargs), change_token=None)

        monkeypatch.setattr(fs.storage, "_info", without_token)
        async with fs.files(scope=CallScope([B], [B])) as files:
            note = tmp_path / "workspace/project/B/SUMMARY.md"
            note.parent.mkdir(parents=True)
            first = await files.write_bytes(B, b"one")
            assert first.change_token and first.change_token == (await files.read_blob(B)).change_token
            second = await files.write_bytes(B, b"two", condition=WriteCondition.match(first.change_token))
            note.write_bytes(b"new")
            with pytest.raises(FileSystemError) as error:
                await files.write_bytes(B, b"old", condition=WriteCondition.match(second.change_token))
            assert error.value.code == "file_conflict"
            with pytest.raises(FileSystemError) as error:
                await files.unlink(B, expected_token=second.change_token)
            assert error.value.code == "file_conflict" and note.read_bytes() == b"new"


@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_touch_keeps_same_content_visible_before_refresh(make_app, backend):
    components = storage_components(backend)
    async with make_app(components=components) as app:
        app.scheduler = True
        await run(app, "shell", cmd=f"mkdir -p remefs://project/A && echo blueberry > {A}")
        note = "remefs://project/A/note.md"
        await run(app, "shell", cmd=f"echo blueberry > {note}")
        await run(app, "update_frontmatter", path=note, key="memory_tags", value=["fruit"])
        await run(app, "reconcile_indexes")

        async def results():
            return (
                await run(app, "search", query="blueberry"),
                await run(app, "search", tags=["fruit"]),
                await run(app, "list_context", type="project"),
                [node.path for node in await indexes(app)[2].get_nodes()],
            )

        original = await results()
        assert original[0] and original[1]["total_files"] == 1 and original[2]["project"]["items"]
        assert len(original[3]) == 2
        await run(app, "shell", cmd=f"touch {A} {note}")
        assert await results() == original


async def test_conflicted_rebuild_keeps_published_snapshots(make_app, tmp_path, monkeypatch):
    prepare_notes(tmp_path / "workspace/project")
    async with make_app() as app:
        app.scheduler = True
        await run(app, "reconcile_indexes")
        read = ScopedFileOps.read_blob

        async def conflict(self, path, **kwargs):
            if str(path) == A:
                raise FileSystemError("file_conflict", "concurrent update")
            return await read(self, path, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "read_blob", conflict)
            for index in indexes(app):
                with pytest.raises(FileSystemError) as failure:
                    await index.rebuild()
                assert failure.value.code == "file_conflict"
                assert set(index.sources) == {A, B} and index._needs_rebuild
        assert "yesterday" in await run(app, "search", query="yesterday")
        await run(app, "refresh_indexes")
        assert all(set(index.sources) == {A, B} and not index._needs_rebuild for index in indexes(app))


async def test_coarse_local_checks_share_budget_without_rereading_writes(make_app, tmp_path, monkeypatch):
    from reme.plugins.file_system.schema import WriteCondition

    async with make_app() as app:
        fs = indexes(app)[0].file_system
        original = fs.storage._info
        monkeypatch.setattr(
            fs.storage, "_info", lambda *args, **kwargs: replace(original(*args, **kwargs), change_token=None)
        )
        path = tmp_path / "workspace/project/B/SUMMARY.md"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"old")
        monkeypatch.setattr(fs, "limits", fs.limits.model_copy(update={"max_total_read_bytes": 3}))
        scope = CallScope([B], [B])
        for operation in ("replace", "unlink", "touch"):
            async with fs.files(scope=scope) as files:
                token = (await files.read_blob(B)).change_token
                with pytest.raises(FileSystemError) as error:
                    if operation == "replace":
                        await files.write_bytes(B, b"new", condition=WriteCondition.match(token))
                    elif operation == "unlink":
                        await files.unlink(B, expected_token=token)
                    else:
                        await files.set_times(B, mtime_ns=1, expected_token=token)
                assert error.value.code == "limit_exceeded" and path.read_bytes() == b"old"

        # Buffered writes check the actual contents at publication, even for same-size edits.
        path.write_bytes(b"bad")
        async with fs.files(scope=scope) as files:
            with pytest.raises(FileSystemError) as error:
                await files.write_bytes(B, b"new", condition=WriteCondition.match(token))
            assert error.value.code == "file_conflict" and path.read_bytes() == b"bad"

        async def chunks():
            yield b"n"
            yield b"ew"

        async with fs.files(scope=scope) as files:
            receipt = await files.write_bytes(B, chunks())
            assert receipt.change_token == (await files.read_blob(B)).change_token
            await files.set_times(B, atime_ns=1_000_000_000)
            assert path.stat().st_atime_ns == 1_000_000_000
