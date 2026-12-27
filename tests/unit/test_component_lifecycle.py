"""Resource and binding invariants across replacement, rollback and restart."""

import asyncio
import threading

import pytest


@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_components_are_rebuilt_for_each_application(make_app, backend):
    async with make_app() as first:
        old = first.component_group("file_system")["default"]
        assert old.storage is first.component_group("storage")["local"]
    assert not old.is_started and not old.storage.is_started
    async with make_app(components={"storage": {"local": {"backend": backend}}}) as second:
        new = second.component_group("file_system")["default"]
        assert new is not old
        assert new.storage is second.component_group("storage")["local"]
        assert new.storage.backend == backend
        assert (await second.call("shell", cmd="echo ready")).answer == "ready\n"


@pytest.mark.parametrize("cancels,close_error", [(0, False), (1, False), (3, True)])
async def test_failed_start_joins_native_workers(make_app, tmp_path, monkeypatch, cancels, close_error):
    app = make_app()
    fs = app.component_group("file_system")["default"]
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
