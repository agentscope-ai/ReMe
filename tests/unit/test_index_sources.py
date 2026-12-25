"""Maintain all four indexes against the same workspace as ordinary Shell calls."""

import pytest

from reme.components.file_system.runtime.files import ScopedFileOps
from reme.schema.file_path import RemePath
from reme.schema.file_system_error import FileSystemError

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("storage_workspace", ["local", "sftp"], indirect=True)]
A = "remefs://project/A/SUMMARY.md"
B = "remefs://project/B/SUMMARY.md"
KINDS = ("keyword_index", "tag_index", "file_graph", "context_index")


def indexes(app):
    return [app.context.components[kind]["default"] for kind in KINDS]


async def run(app, job, **kwargs):
    result = await app.run_job(job, **kwargs)
    assert result.success, result.answer
    return result.answer


def replace_with_link(path):
    path.unlink(missing_ok=True)
    try:
        path.symlink_to("../B/SUMMARY.md")
    except OSError as exc:
        pytest.skip(f"Cannot create a symlink: {exc}")


async def check_b(app):
    # A query must not silently reconcile and mask a broken refresh.
    app.context.schedule_cron = True
    for index in indexes(app):
        assert index.source_snapshot_valid and set(index.sources) == {B}
    assert await run(app, "search", query="blueberry") == f"{B}\n[1-1] blueberry"
    assert not await run(app, "search", query="yesterday")
    assert (await run(app, "search", tags=["old"]))["total_files"] == 0
    graph = app.context.components["file_graph"]["default"]
    assert [node.path for node in await graph.get_nodes()] == ["project/B/SUMMARY.md"]
    assert (await run(app, "list_context", type="project"))["project"]["items"] == [
        {"project_name": "B", "path": "remefs://project/B", "summary": "blueberry"}
    ]
    assert await run(app, "shell", cmd=f"cat {B}") == "blueberry"


@pytest.mark.parametrize("stage", ["cold", "refresh", "restart", "after_scan"])
async def test_link_never_becomes_a_source(storage_workspace, stage, monkeypatch):
    start, project = storage_workspace
    a, b = project / "A/SUMMARY.md", project / "B/SUMMARY.md"
    for path in (a, b):
        path.parent.mkdir(parents=True)
    b.write_text("blueberry")
    if stage == "cold":
        replace_with_link(a)
    elif stage == "restart":
        a.write_text("---\nmemory_tags: [old]\n---\nyesterday")
        async with start() as app:
            await run(app, "reconcile_indexes")
            assert all(A in index.sources for index in indexes(app))
        replace_with_link(a)

    async with start() as app:
        if stage == "refresh":
            await run(app, "reconcile_indexes")
            await run(app, "shell", cmd=f"echo yesterday > {A}")
            await run(app, "refresh_indexes")
            assert all(A in index.sources for index in indexes(app))
            await run(app, "shell", cmd=f"echo updated > {A}")
            replace_with_link(a)
            app.context.schedule_cron = True
            assert not await run(app, "search", query="yesterday")
            await run(app, "refresh_indexes")
            reader = indexes(app)[0].source_reader
            assert all(key[0] != A or key[2] is not None for key in reader.cache)
        else:
            with monkeypatch.context() as patch:
                if stage == "after_scan":
                    a.write_text("yesterday")
                    collect = ScopedFileOps.collect

                    async def swap(self, path):
                        if str(path) == A and not a.is_symlink():
                            replace_with_link(a)
                        return await collect(self, path)

                    patch.setattr(ScopedFileOps, "collect", swap)
                else:
                    stat = ScopedFileOps.stat

                    async def no_probe(self, path, **kwargs):
                        assert str(path) != A, "a complete inventory already excluded the link"
                        return await stat(self, path, **kwargs)

                    patch.setattr(ScopedFileOps, "stat", no_probe)
                await run(app, "reconcile_indexes")

        await check_b(app)
        for cmd in (f"cat {A}", "ls remefs://project/A"):
            rejected = await app.run_job("shell", cmd=cmd)
            assert not rejected.success and rejected.metadata["reme_shell"]["error"]["code"] == "invalid_path"
        assert a.is_symlink() and b.read_text() == "blueberry"
        for index in indexes(app):
            await index.clear()
            await index.rebuild()
        await check_b(app)


@pytest.mark.parametrize("code", ["invalid_path", "permission_denied", "io_error"])
async def test_uncertain_read_is_not_a_removal(storage_workspace, code, monkeypatch):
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
        result = await app.run_job("refresh_indexes")
        assert not result.success and all(kind in result.answer for kind in KINDS)
        assert all(A in index.sources for index in indexes(app))
