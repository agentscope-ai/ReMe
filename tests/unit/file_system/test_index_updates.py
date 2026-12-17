"""Exercise the file tools, maintenance and public search jobs with the Rust index together."""

import asyncio
import hashlib

import pytest

from reme import Application
from reme.components.index.base import BaseIndex
from reme.components.index.keyword.bm25 import BM25Index
from reme.config import resolve_app_config
from reme.components.index.snapshot import InvalidSnapshot, bucket_for
from reme.schema.file_system import FileSystemError
from reme.schema.shell import WriteRequest
from reme.components.file_system import CallScope
from reme.schema.file_path import RemePath
from reme.schema.shell import EditRequest, PatchRequest, ShellRequest


def application(workspace, backend, *, jobs=None, source_dirs=("remefs://daily",), window_lines=8):
    return Application(
        workspace_dir=str(workspace),
        jobs={
            "search": {"backend": "base", "steps": [{"backend": "search_step"}]},
            **(jobs or {}),
        },
        enable_logo=False,
        log_config=False,
        log_to_file=False,
        service={"backend": "http"},
        components={
            "storage": {"source": {"backend": backend}},
            "file_system": {"default": {"backend": "base", "storage": "source"}},
            "tag_index": {"default": {"backend": "local", "source_dirs": list(source_dirs)}},
            "keyword_index": {
                "default": {"backend": "bm25", "source_dirs": list(source_dirs), "window_lines": window_lines}
            },
        },
    )


SCOPE = CallScope(read_paths=["remefs://"], write_paths=["remefs://"])
URI = "remefs://daily/a.md"


async def write(fs, uri, text, *, create=False):
    await fs.write(WriteRequest(path=uri, content=text, mode="create" if create else "replace"), scope=SCOPE)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_public_job_original_lines_incremental_publish_and_restart(tmp_path, backend, monkeypatch):
    async with application(tmp_path, backend) as app:
        index = app.context.components["keyword_index"]["default"]
        fs = index.file_system
        initial = await app.run_job("search", query="bird")
        assert not initial.success and initial.metadata["error"]["code"] == "index_rebuilding"
        patch = (
            "*** Begin Patch\n*** Add File: daily/a.md\n"
            "+---\n+name: metadataonly\n+---\n+\n+before\n+kingfisher\n+after\n*** End Patch"
        )
        await fs.apply_patch(PatchRequest(patch=patch), scope=SCOPE)
        await write(fs, "remefs://daily/b.md", "other kingfisher")
        await index.refresh()
        result = await app.run_job("search", query="kingfisher", context_lines=1)
        assert result.success, result
        hit = next(row for row in result.metadata["results"] if row["path"] == URI)
        passage = hit["passages"][0]
        assert (passage["matched_lines"], passage["start_line"], passage["end_line"], passage["content"]) == (
            [6],
            5,
            7,
            "before\nkingfisher\nafter\n",
        )
        assert not (await app.run_job("search", query="metadataonly")).metadata["results"]
        assert str(index.snapshot.head) == "remefs://indexes/bm25/default/head.bin"
        parts = index.snapshot.buckets.copy()
        await fs.edit(EditRequest(path=URI, old="before\n", new="extra\nbefore\n"), scope=SCOPE)
        stale = await app.run_job("search", query="kingfisher", context_lines=0)
        assert [row["path"] for row in stale.metadata["results"]] == ["remefs://daily/b.md"]
        generation = index.snapshot.version
        with monkeypatch.context() as patcher:

            async def fail(*args, **kwargs):
                raise OSError("publish interrupted")

            patcher.setattr(index.snapshot, "publish", fail)
            with pytest.raises(OSError, match="interrupted"):
                await index.refresh()
        assert index.snapshot.version == generation and URI in index.sources
        await index.refresh()
        assert {b for b in parts if parts[b] != index.snapshot.buckets[b]} == {bucket_for(URI)}
        restricted = await app.run_job(
            "search", query="kingfisher", context_lines=0, _allowed_paths=[str(tmp_path / "daily" / "a.md")], limit=1
        )
        hits = restricted.metadata["results"]
        if backend == "local":
            assert [p for r in hits for p in r["passages"]] == [
                dict(start_line=7, end_line=7, matched_lines=[7], content="kingfisher\n")
            ]
        else:
            assert hits == []
        generation = index.snapshot.version
        index.enqueue_path(RemePath.parse(URI))
        await index.refresh()
        assert index.snapshot.version == generation
        shell = await fs.shell(ShellRequest(cmd=f"mv {URI} remefs://daily/moved.md"), scope=SCOPE)
        assert shell.exit_code == 0 and len(index._pending) == 2
    async with application(tmp_path, backend) as app:
        index = app.context.components["keyword_index"]["default"]
        await index.reconcile()
        hits = (await app.run_job("search", query="kingfisher", context_lines=0)).metadata["results"]
        assert {row["path"] for row in hits} == {"remefs://daily/moved.md", "remefs://daily/b.md"}
        assert URI not in index.sources
        await index.file_system.shell(ShellRequest(cmd="rm remefs://daily/b.md"), scope=SCOPE)
        await index.rebuild()
        assert list(index.sources) == ["remefs://daily/moved.md"]
    assert (tmp_path / "indexes/bm25/default/head.bin").exists() == (backend == "local")


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["part", "manifest"])
@pytest.mark.parametrize("managed", [True, False])
async def test_corruption_rebuilds_only_when_sources_exist(tmp_path, target, managed):
    roots = [URI.rsplit("/", 1)[0]] if managed else []
    async with application(tmp_path, "local", source_dirs=roots) as app:
        index = app.context.components["keyword_index"]["default"]
        if managed:
            await write(index.file_system, URI, "kingfisher")
            await index.rebuild()
        else:
            await index.add_docs({"a": "kingfisher"})
            await index.dump()
        pages = next(iter(index.snapshot.buckets.values()))
        path = index.snapshot.parts.child(pages[0] + ".bin") if target == "part" else index.snapshot.head
        physical = tmp_path / path.relative
        physical.write_bytes(b"damaged")
    if not managed:
        with pytest.raises((InvalidSnapshot, RuntimeError), match="(?i)(restore|start|checksum)"):
            async with application(tmp_path, "local", source_dirs=[]):
                pytest.fail("manual index must fail startup")
        assert physical.read_bytes() == b"damaged"
        return
    async with application(tmp_path, "local", source_dirs=roots) as app:
        index = app.context.components["keyword_index"]["default"]
        with pytest.raises(FileSystemError, match="rebuilding"):
            await index.search_files("kingfisher", 1)
        await index.refresh()
        assert (await index.search_files("kingfisher", 1))[0].passages[0].matched_lines == [1]
        if target == "part":
            assert hashlib.sha256(physical.read_bytes()).hexdigest() == physical.stem


@pytest.mark.asyncio
async def test_cancelled_reconciliation_retries_and_preserves_concurrent_writes(tmp_path, monkeypatch):
    async with application(tmp_path, "local") as app:
        index = app.context.components["keyword_index"]["default"]
        await index.rebuild()
        (tmp_path / "daily/external.md").write_text("outside ReMe", encoding="utf-8")
        scanning = asyncio.Event()

        async def slow_scan():
            scanning.set()
            await asyncio.Event().wait()

        async with asyncio.timeout(5):
            with monkeypatch.context() as patcher:
                patcher.setattr(index, "_changed_paths", slow_scan)
                task = asyncio.create_task(index.reconcile())
                try:
                    await scanning.wait()
                    await write(index.file_system, URI, "new note")
                    await index.refresh()
                    assert URI not in index.sources
                finally:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task

            await index.refresh()
            assert set(index.sources) == {URI, "remefs://daily/external.md"}


@pytest.mark.asyncio
async def test_index_refresh_populates_sqlite(tmp_path):
    job = resolve_app_config()["jobs"]["refresh_indexes"]
    job["cron"] = "* * * * * *"
    job["steps"] = job["steps"][:2]
    async with application(tmp_path, "sqlite", jobs={"refresh_indexes": job}) as app:
        fs = app.context.components["file_system"]["default"]
        await fs.apply_patch(
            PatchRequest(patch="*** Begin Patch\n*** Add File: daily/cron.md\n+heron\n*** End Patch"), scope=SCOPE
        )
        async with asyncio.timeout(15):
            while True:
                result = await app.run_job("search", query="heron")
                if result.success and result.metadata["results"]:
                    break
                await asyncio.sleep(0.05)
        assert result.metadata["results"][0]["passages"][0]["matched_lines"] == [1]
        assert not (tmp_path / "daily/cron.md").exists()


async def startup_record(app):
    async with asyncio.timeout(5):
        while True:
            records = app.context.history.get_job_status("reconcile_indexes")["reconcile_indexes"]
            if records and records[-1]["status"] != "running":
                return records[-1]
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_index_jobs_run_serially_and_isolate_failures(tmp_path, monkeypatch):
    config = resolve_app_config(workspace_dir=str(tmp_path), log_config=False, log_to_file=False)
    calls = []
    active = False

    async def record(index, **kwargs):
        nonlocal active
        assert not active
        active = True
        calls.append(index.component_type)
        await asyncio.sleep(0)
        active = False
        if isinstance(index, BM25Index):
            raise OSError("offline")

    monkeypatch.setattr(BaseIndex, "reconcile", record)
    config["jobs"]["reconcile_indexes"]["supervisor"] = False
    expected = ["keyword_index", "tag_index", "file_graph"]
    async with Application(**config) as app:
        initial = await startup_record(app)
        assert initial["status"] == "failed" and "keyword_index: offline" in initial["error"]
        assert calls == expected
        for name in ("reconcile_indexes", "refresh_indexes"):
            if name == "refresh_indexes":
                monkeypatch.setattr(BaseIndex, "refresh", record)
            calls.clear()
            result = await app.run_job(name)
            assert not result.success and "keyword_index: offline" in result.answer
            assert calls == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_periodic_check_recovers_unreported_changes(tmp_path, backend):
    config = resolve_app_config(workspace_dir=str(tmp_path), log_config=False, log_to_file=False)
    config["components"]["storage"] = {"local": {"backend": backend}}
    async with Application(**config) as app:
        job = app.context.jobs["reconcile_indexes"]
        refresh = app.context.jobs["refresh_indexes"]
        assert refresh.cron_expr == "* * * * * */30" and not refresh.enable_serve
        assert (await startup_record(app))["status"] == "succeeded"
        assert job.cron_expr == "0 3 * * *" and not job.enable_serve
        indexes = [app.context.components[k]["default"] for k in ("keyword_index", "tag_index", "file_graph")]
        for index in indexes:
            # Drive refreshes explicitly and simulate a missed notification on either backend.
            assert index.source_snapshot_valid
            index._unsubscribe()
        fs = indexes[0].file_system
        if backend == "local":
            (tmp_path / "daily/a.md").write_text("heron", encoding="utf-8")
        else:
            await write(fs, URI, "heron")
        for index in indexes:
            await index.refresh()
            assert URI not in index.sources

        async def check():
            assert (await app.run_job("reconcile_indexes")).success

        await check()
        versions = [index.sources[URI].version for index in indexes]
        await write(fs, URI, "updated heron")
        await check()
        assert all(index.sources[URI].version != version for index, version in zip(indexes, versions))
        assert (await fs.shell(ShellRequest(cmd=f"rm {URI}"), scope=SCOPE)).exit_code == 0
        await check()
        assert all(URI not in index.sources for index in indexes)


@pytest.mark.asyncio
async def test_slow_source_scan_does_not_hold_startup_requests_or_shutdown(tmp_path, monkeypatch):
    scanning = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_sources(self):
        scanning.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        yield

    config = resolve_app_config(workspace_dir=str(tmp_path), log_config=False, log_to_file=False)
    monkeypatch.setattr(BM25Index, "_sources", slow_sources)
    async with asyncio.timeout(5):
        async with Application(**config) as app:
            await scanning.wait()
            result = await app.run_job("reconcile_indexes")
            assert not result.success and "already running" in result.answer
            assert (await app.run_job("shell", cmd=f"printf 'still responsive' > {URI}")).success
            refresh = asyncio.create_task(app.run_job("refresh_indexes"))
            await asyncio.sleep(0)
            assert not refresh.done()
            refresh.cancel()
            with pytest.raises(asyncio.CancelledError):
                await refresh
            for kind in ("keyword_index", "tag_index", "file_graph"):
                assert RemePath.parse(URI) in app.context.components[kind]["default"]._pending
            assert (await app.run_job("shell", cmd=f"cat {URI}")).answer == "still responsive"
        assert cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_bucket_spans_pages_and_rebuild_collects_orphans(tmp_path, backend, monkeypatch):
    async with application(tmp_path, backend) as app:
        index = app.context.components["keyword_index"]["default"]
        fs = index.file_system
        fs.limits = fs.limits.model_copy(update={"max_file_bytes": 1600})
        await fs.shell(ShellRequest(cmd="mkdir -p remefs://daily"), scope=SCOPE)
        await write(fs, URI, "\n".join(f"kingfisher bird{i}" for i in range(80)))
        bucket = bucket_for(URI)
        other = next(uri for i in range(4096) if bucket_for(uri := f"remefs://daily/other{i}.md") == bucket)
        await write(fs, other, "kingfisher")
        await index.rebuild()
        old_pages = set(index.snapshot.buckets[bucket])
        assert len(old_pages) > 1
        assert len(index.sources.groups[bucket]) == 2
        fresh = await index.search_files("kingfisher", 5, context_lines=0)
        await index.load()
        assert await index.search_files("kingfisher", 5, context_lines=0) == fresh
        with monkeypatch.context() as patcher:
            from unittest.mock import AsyncMock

            original_read = fs.storage.read_bytes
            reads = []

            def count_read(path):
                reads.append(path)
                return original_read(path)

            patcher.setattr(fs.storage, "read_bytes", count_read)
            publish = AsyncMock(wraps=index.snapshot.publish)
            patcher.setattr(index.snapshot, "publish", publish)
            index.enqueue_path(RemePath.parse(URI))
            await index.refresh()
            await index.refresh()
            assert reads == []
            publish.assert_not_awaited()
        await write(fs, URI, "kingfisher")
        await index.refresh()
        async with fs.files(scope=index.snapshot.scope) as files:
            for page in old_pages - set(index.snapshot.buckets[bucket]):
                assert await files.exists(index.snapshot.parts.child(page + ".bin")) is None
            orphan = index.snapshot.parts.child(hashlib.sha256(b"unused").hexdigest() + ".bin")
            await files.write_bytes(orphan, b"unused")
        await index.rebuild()
        async with fs.files(scope=index.snapshot.scope) as files:
            assert await files.exists(orphan) is None


@pytest.mark.asyncio
async def test_rank_within_scoped_sources_and_tags_before_top_k(tmp_path):

    async with application(tmp_path, "local", source_dirs=["remefs://daily", "remefs://digest"]) as app:
        index = app.context.components["keyword_index"]["default"]
        fs = index.file_system
        await fs.shell(ShellRequest(cmd="mkdir -p remefs://digest/wiki"), scope=SCOPE)
        await write(fs, URI, "bluebird bluebird bluebird")
        await write(fs, "remefs://digest/wiki/guide.md", "bluebird\nbluebird")
        await index.rebuild()
        result = await app.run_job("search", query="bluebird", limit=1, path="digest/wiki", context_lines=0)
        assert result.metadata["results"][0]["path"] == "remefs://digest/wiki/guide.md"
        tags = app.context.components["tag_index"]["default"]
        await write(fs, "remefs://digest/wiki/guide.md", "---\nmemory_tags: [research]\n---\nbluebird")
        await tags.rebuild()
        await index.refresh()
        response = await app.run_job("search", query="bluebird", tags=["research"], limit=1)
        assert response.metadata["results"][0]["path"] == "remefs://digest/wiki/guide.md"


@pytest.mark.asyncio
async def test_reader_retries_if_writer_retires_a_page_while_restoring(tmp_path, monkeypatch):
    async with application(tmp_path, "sqlite") as writer_app:
        writer = writer_app.context.components["keyword_index"]["default"]
        fs = writer.file_system
        await fs.shell(ShellRequest(cmd="mkdir -p remefs://daily"), scope=SCOPE)
        await write(fs, URI, "kingfisher")
        await writer.rebuild()
        from reme.components.index.keyword import BM25Index

        async with BM25Index(
            name=writer.name, file_system=fs, source_dirs=[str(p) for p in writer.source_dirs]
        ) as reader:
            read_bucket = reader.snapshot.read_bucket
            old_version = reader.snapshot.version

            async def race(pages):
                if reader.snapshot.version == old_version:
                    await write(fs, URI, "seagull")
                    await writer.refresh()
                return await read_bucket(pages)

            monkeypatch.setattr(reader.snapshot, "read_bucket", race)
            await reader.load()
            assert reader.snapshot.version == writer.snapshot.version
            assert (await reader.search_files("seagull", 1))[0].path == URI


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_file_ranking_and_merged_evidence(tmp_path, backend):
    async with application(tmp_path, backend) as app:
        index = app.context.components["keyword_index"]["default"]
        fs = index.file_system
        await fs.shell(ShellRequest(cmd="mkdir -p remefs://daily"), scope=SCOPE)
        near = ["check"] * 80
        near[9], near[11], near[39] = "SQLite", "rollback", "rollback"
        far = near.copy()
        far[11], far[79] = far[79], far[11]
        await write(fs, URI, "\n".join(near))
        await write(fs, "remefs://daily/far.md", "\n".join(far))
        await write(fs, "remefs://daily/short.md", "SQLite")
        await write(fs, "remefs://daily/empty.md", "---\nname: metadataonly\n---\n")
        await index.rebuild()
        assert index.n_docs == 3 and len(index.sources) == 4
        for radius in (0, 2):
            result = await app.run_job("search", query="SQLite rollback", limit=1, context_lines=radius)
            assert result.success, result
            (hit,) = result.metadata["results"]
            assert hit["path"] == URI and hit["coverage"] > 0
            bounds = [(p["start_line"], p["end_line"], p["matched_lines"]) for p in hit["passages"]]
            assert bounds == (
                [(8, 14, [10, 12]), (38, 42, [40])] if radius else [(10, 10, [10]), (12, 12, [12]), (40, 40, [40])]
            )
        await index.load()
        assert (await index.search_files("sqlite rollback", 1))[0].path == URI
        # One file can supply fresh evidence to later queries in the same tool context.
        first = await app.run_job("search", query="sqlite", path=URI)
        later = await app.run_job("search", query="rollback", path=URI)
        assert first.metadata["results"][0]["passages"][0]["matched_lines"] == [10]
        assert [p["matched_lines"] for p in later.metadata["results"][0]["passages"]] == [[12], [40]]


def test_text_budget_retains_strong_late_evidence_and_valid_utf8():
    from reme.components.index.keyword.lines import RankedFile, Source, source_passages
    from reme.schema.file_system import FileBlob

    text = "rare\n" + "prefix" * 100 + "\n关键证据\nend\n"
    row = RankedFile(
        URI, 1.2, 2.3, Source("v1", 4, 0, True, hashlib.sha256(text.encode()).hexdigest(), None), (3, 1), False
    )
    hit = source_passages(row, FileBlob(text.encode(), "v1", None), 2, 8)
    assert hit.truncated
    (passage,) = hit.passages
    assert (passage.start_line, passage.end_line, passage.content, passage.matched_lines) == (3, 3, "关键", [3])


@pytest.mark.asyncio
async def test_ranking_window_reuses_snapshot_and_parser_settings_trigger_rebuild(tmp_path):
    import json
    from reme.components.index.snapshot import digest, encode

    async with application(tmp_path, "local") as app:
        index = app.context.components["keyword_index"]["default"]
        await index.file_system.shell(ShellRequest(cmd="mkdir -p remefs://daily"), scope=SCOPE)
        await write(index.file_system, URI, "---\nname: header\n---\nsqlite\n\n\n\nrollback\n")
        await index.rebuild()
        assert index.sources[URI].body_offset == 3
        wide = (await index.search_files("sqlite rollback", 1))[0]
        generation = index.snapshot.version
    async with application(tmp_path, "local", window_lines=4) as app:
        index = app.context.components["keyword_index"]["default"]
        narrow = (await index.search_files("sqlite rollback", 1))[0]
        assert index.snapshot.version == generation
        assert wide.coverage > narrow.coverage and wide.score == narrow.score
        head = tmp_path / index.snapshot.head.relative
        parts = tmp_path / index.snapshot.parts.relative
        first_page = parts / (head.read_bytes().hex() + ".bin")
        manifest = json.loads(first_page.read_bytes()[32:])
        manifest["settings"] = digest(encode({**index._settings, "source_dirs": list(map(str, index.source_dirs))}))
        encoded = encode(manifest)
        page = bytes(32) + encoded
        (parts / (digest(page) + ".bin")).write_bytes(page)
        head.write_bytes(bytes.fromhex(digest(page)))
    async with application(tmp_path, "local") as app:
        index = app.context.components["keyword_index"]["default"]
        with pytest.raises(FileSystemError, match="rebuilding"):
            await index.search_files("sqlite", 1)
        await index.refresh()
        assert (await index.search_files("sqlite rollback", 1))[0] == wide
