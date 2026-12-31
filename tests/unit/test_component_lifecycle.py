"""Resource and binding invariants across replacement, rollback and restart."""

import asyncio
import threading

import pytest
from reme_app import FlowError, RuntimePlan

from reme import ReMe
from reme.plugins.file_system.components.storage import LocalStorage
from reme.plugins.file_system.runtime.records import writable


async def test_restored_application_owns_shared_file_resources(tmp_path):
    plan = ReMe.plan(
        {
            "plugins": ["file-system"],
            "workspace": {"root": str(tmp_path)},
            "components": {"storage": {"second": {"backend": "local"}}},
        },
    )
    assert ("local_workspace", "default") in plan.registry.factories
    plan = RuntimePlan.restore(ReMe, plan.payload)
    async with ReMe(runtime_plan=plan, lazy_components=True) as app:
        mount = await app.component("storage", "local")
        workspace = mount.workspace
        assert workspace is await app.component("local_workspace")
        fs = await app.component("file_system")
        index = await app.component("tag_index")
        await index.refresh()
        asset = app.config.workspace.workspace_path("resource_dir").child("sample.txt")
        note = app.config.workspace.workspace_path("project_dir").child("sample.md")
        async with fs.files(scope=writable(asset, note)) as files:
            await files.write_bytes(asset, b"ok")
            await files.write_bytes(note, b"---\nmemory_tags: [sample]\n---\n# Sample")
        assert (app.paths.resource / "sample.txt").read_bytes() == b"ok"
        await index.refresh()
        assert index.n_files == 1
        second = await app.component("storage", "second")
        assert second.workspace is fs.storage.workspace is workspace
        assert second.update_locks is fs.storage.update_locks
        assert second.resource_lock is fs.storage.resource_lock
        await second.close()
        with pytest.raises(FlowError, match="Workspace already in use"):
            async with ReMe(plugins=["file-system"], workspace={"root": str(tmp_path)}):
                pytest.fail("The application still owns the workspace")
    assert not fs.is_started and not fs.storage.is_started and not workspace.is_started
    async with ReMe(plugins=["file-system"], workspace={"root": str(tmp_path)}):
        pass


async def test_standalone_local_storage_owns_only_its_default_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    async with LocalStorage() as first:
        workspace = first.workspace
        async with LocalStorage(refs={"workspace": workspace}) as second:
            assert second.workspace is workspace
            with first._staging_name() as name:
                assert second._private((name,))
            assert not second._private((name,))
        assert workspace.is_started
    assert not workspace.is_started


@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_components_are_rebuilt_for_each_application(make_app, backend):
    async with make_app() as first:
        old = await first.component("file_system")
        assert old.storage is await first.component("storage", "local")
    assert not old.is_started and not old.storage.is_started
    async with make_app(components={"storage": {"local": {"backend": backend}}}) as second:
        new = await second.component("file_system")
        assert new is not old
        assert new.storage is await second.component("storage", "local")
        assert new.storage.backend == backend
        assert (await second.call("shell", cmd="echo ready")).answer == "ready\n"


async def test_shutdown_waits_for_lazy_storage_start(make_app, monkeypatch):
    entered, resume = asyncio.Event(), asyncio.Event()
    start = LocalStorage._start

    async def pause(storage):
        entered.set()
        await resume.wait()
        await start(storage)

    monkeypatch.setattr(LocalStorage, "_start", pause)
    app = make_app(lazy_components=True)
    await app.start()
    async with asyncio.timeout(5):
        access = asyncio.create_task(app.component("file_system"))
        await entered.wait()
        closing = asyncio.create_task(app.close())
        await asyncio.sleep(0)
        resume.set()
        await closing
        with pytest.raises(FlowError, match="not_started"):
            await access
    assert not any(component.is_started for component in app.graph.items.values())


@pytest.mark.parametrize("cancels,close_error", [(0, False), (1, False), (3, True)])
async def test_failed_start_joins_native_workers(make_app, tmp_path, monkeypatch, cancels, close_error):
    app = make_app()
    fs = app.loaded_component("file_system")
    engine = fs.engine
    blocked = tmp_path / "workspace/project"
    blocked.parent.mkdir(exist_ok=True)
    blocked.write_text("not a directory")
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    step = engine.step

    async def hold(function, *args):
        if getattr(function, "__self__", None) is engine.native and function.__name__ == "close":

            def close():
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
                function()
                if close_error:
                    raise RuntimeError("secondary close error")

            return await step(close)
        return await step(function, *args)

    monkeypatch.setattr(engine, "step", hold)
    task = asyncio.create_task(app.start())
    try:
        await asyncio.wait_for(entered.wait(), 4)
        pool = engine.pool
        for _ in range(cancels):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done() and fs._lock.locked()
    finally:
        release.set()
    with pytest.raises(Exception, match="project"):
        await task
    await fs.close()
    assert engine.pool is engine.native is None
    with pytest.raises(RuntimeError, match="shutdown"):
        pool.submit(bool)
    monkeypatch.setattr(engine, "step", step)
    blocked.unlink()
    async with app:
        fresh = engine.pool
        assert fresh and fresh is not pool
    with pytest.raises(RuntimeError, match="shutdown"):
        fresh.submit(bool)
