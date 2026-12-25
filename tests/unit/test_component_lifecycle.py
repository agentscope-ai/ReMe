"""Resource and binding invariants across replacement, rollback and restart."""

import asyncio
import threading

import pytest

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("backend", ["http", "mcp"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_client_restart_after_transport_close_fails(monkeypatch, backend, cancel):
    from fastmcp import FastMCP

    from reme.components.client import HttpClient, MCPClient

    client = HttpClient(base_url="http://test") if backend == "http" else MCPClient(transport=FastMCP("test"))
    await client.start()
    previous = client.client
    method = "aclose" if backend == "http" else "__aexit__"
    close = getattr(previous, method)

    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def fail_after_close(*args):
        entered.set()
        await release.wait()
        await close(*args)
        closed.set()
        raise RuntimeError("close failed")

    monkeypatch.setattr(previous, method, fail_after_close)
    task = asyncio.create_task(client.close())
    await asyncio.wait_for(entered.wait(), 5)
    if cancel:
        task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
        await task
    assert closed.is_set()
    assert not client.is_started and client.client is None
    async with client:
        assert client.client is not None and client.client is not previous


@pytest.mark.parametrize("running", [False, True])
async def test_storage_replacement_rebinds_consumers_and_steps(make_app, running, monkeypatch):
    app = make_app()
    await app.start()
    if not running:
        await app.close()
    components = app.context.components
    old = components["storage"]["local"]
    fs = components["file_system"]["default"]
    job = app.context.jobs["shell"]
    config = app.config.components["storage"]["local"]

    instantiate = app._instantiate

    def fail(kind, *args, **kwargs):
        if kind == "file_system":
            raise RuntimeError("failed binding")
        return instantiate(kind, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(app, "_instantiate", fail)
            with pytest.raises(RuntimeError, match="failed binding"):
                await app.replace_component("storage", "local", config={"backend": "local"})
        assert components["file_system"]["default"] is fs and fs.storage is old
        assert app.config.components["storage"]["local"] is config
        assert old.is_started is running
        new = await app.replace_component("storage", "local", config={"backend": "local"})
        assert new.is_started is running and not old.is_started
        current = components["file_system"]["default"]
        assert current.storage is new
        await app.start()
        assert current.is_started and new.is_started
        assert job.single_step.build(app.context).file_system is current
        assert (await app.run_job("shell", cmd="ls remefs://project")).success
    finally:
        await app.close()


@pytest.mark.parametrize("cancels,close_error", [(0, False), (1, False), (3, True)])
async def test_failed_start_joins_native_workers(make_app, tmp_path, monkeypatch, cancels, close_error):
    app = make_app()
    fs = app.context.components["file_system"]["default"]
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
