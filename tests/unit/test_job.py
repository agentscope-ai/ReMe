"""Tests for BaseJob and BackgroundJob."""

# pylint: disable=protected-access,missing-function-docstring,missing-class-docstring,no-self-argument,unused-argument

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from reme.enumeration import ChunkEnum, ComponentEnum
from reme import Application
from reme.core.context import ApplicationContext
from reme.components.base import BaseComponent
from reme.core.registry import ComponentRegistry, R
from reme.components.job.background_job import BackgroundJob
from reme.components.job.base_job import BaseJob
from reme.components.job.cron_job import CronJob
from reme.components.job.stream_job import StreamJob
from reme.schema import ComponentConfig, StreamChunk

# -- BaseJob._resolve_step ---------------------------------------------------


def test_resolve_step_missing_backend():
    job = BaseJob(name="j")
    job.app_context = MagicMock()
    with pytest.raises(ValueError, match="missing the required 'backend'"):
        job._resolve_step(ComponentConfig(backend=""))


def test_resolve_step_unregistered_backend():
    job = BaseJob(name="j")
    job.app_context = SimpleNamespace(registry=ComponentRegistry())
    with pytest.raises(ValueError, match="Unregistered backend"):
        job._resolve_step(ComponentConfig(backend="nonexistent_step"))


# -- BaseJob.__call__ error capture ------------------------------------------


def test_call_captures_exception():
    async def run():
        failing_step = AsyncMock(side_effect=RuntimeError("boom"))

        job = BaseJob(name="j")
        job.app_context = MagicMock()
        job.step_specs = []
        job._build_steps = lambda: [failing_step]

        response = await job()
        assert response.success is False
        assert "boom" in response.answer

    asyncio.run(run())


def test_call_preserves_cause_when_outer_exception_message_is_empty():
    async def run():
        async def failing_step(_context):
            try:
                raise RuntimeError("connection reset by peer")
            except RuntimeError as exc:
                raise ConnectionError() from exc

        job = BaseJob(name="j")
        job.app_context = MagicMock()
        job.step_specs = []
        job._build_steps = lambda: [failing_step]

        response = await job()
        assert response.success is False
        assert response.answer == ("ConnectionError <- RuntimeError: connection reset by peer")

    asyncio.run(run())


def test_base_job_runs_steps_in_order_with_call_overrides():
    async def run():
        seen = {}
        call_order = []

        async def first(ctx):
            call_order.append("first")
            seen.update(ctx.data)

        async def second(_ctx):
            call_order.append("second")

        job = BaseJob(name="j", default_value="from-config")
        job.app_context = MagicMock()
        job.step_specs = []
        job._build_steps = lambda: [first, second]

        response = await job(default_value="from-call", call_only=True)
        assert response.success is True
        assert call_order == ["first", "second"]
        assert seen == {"default_value": "from-call", "call_only": True}

    asyncio.run(run())


def test_stream_job_merges_config_kwargs_into_context():
    async def run():
        seen = {}

        async def step(ctx):
            seen.update(ctx.data)

        queue = asyncio.Queue()
        job = StreamJob(name="j", default_value="from-config")
        job.app_context = MagicMock()
        job.step_specs = []
        job._build_steps = lambda: [step]

        await job(stream_queue=queue)
        done = await queue.get()
        assert done.done is True
        assert seen["default_value"] == "from-config"

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "terminal", "retry"])
async def test_stream_job_logs_terminal_failures(failure):
    async def step(context):
        if failure == "exception":
            raise TimeoutError("provider timed out")
        await context.add_stream_chunk(
            StreamChunk(
                chunk_type=ChunkEnum.ERROR,
                chunk="provider timed out",
                metadata={"will_retry": failure == "retry"},
            ),
        )

    queue = asyncio.Queue()
    job = StreamJob(name="ask_agent")
    job.logger = MagicMock()
    job._build_steps = lambda: [step]
    await job(stream_queue=queue)

    if failure == "exception":
        job.logger.exception.assert_called_once_with("Stream job 'ask_agent' failed: TimeoutError: provider timed out")
    elif failure == "terminal":
        job.logger.error.assert_called_once_with("Stream job 'ask_agent' failed: provider timed out")
    else:
        assert not job.logger.method_calls
    assert (await queue.get()).chunk == "provider timed out"
    assert (await queue.get()).done


# -- Job call counters -------------------------------------------------------


def test_base_job_records_calls_by_name(tmp_path):
    async def run():
        app_context = ApplicationContext(workspace_dir=str(tmp_path))
        job = BaseJob(name="search", app_context=app_context)
        app_context.jobs[job.name] = job

        await job()
        await job()

        assert app_context.get_job_count("search") == 2

    asyncio.run(run())


def test_stream_job_subclass_records_calls_by_job_name(tmp_path):
    async def run():
        class ProjectStreamJob(StreamJob):
            pass

        app_context = ApplicationContext(workspace_dir=str(tmp_path))
        job = ProjectStreamJob(name="chat", app_context=app_context)
        app_context.jobs[job.name] = job

        await job(stream_queue=asyncio.Queue())

        assert app_context.get_job_count("chat") == 1

    asyncio.run(run())


def test_background_job_records_calls_by_name(tmp_path):
    async def run():
        app_context = ApplicationContext(workspace_dir=str(tmp_path))
        job = BackgroundJob(name="watch", app_context=app_context)
        app_context.jobs[job.name] = job

        await job()

        assert app_context.get_job_count("watch") == 1

    asyncio.run(run())


def test_cron_job_records_each_triggered_execution(tmp_path):
    async def run():
        app_context = ApplicationContext(workspace_dir=str(tmp_path))
        job = CronJob(name="nightly", cron="* * * * *", app_context=app_context)
        app_context.jobs[job.name] = job
        job._stop_event = asyncio.Event()
        waits = 0

        async def wait_once(_delay):
            nonlocal waits
            waits += 1
            if waits > 1:
                job._stop_event.set()

        job._wait_or_stop = wait_once
        job._next_fire_delay = lambda: 0.0
        job._build_steps = lambda: []

        await job()

        assert app_context.get_job_count("nightly") == 1

    asyncio.run(run())


# -- BaseJob._start requires app_context ------------------------------------


def test_start_without_app_context_raises():
    async def run():
        job = BaseJob(name="j")
        with pytest.raises(RuntimeError, match="app_context must be provided"):
            await job._start()

    asyncio.run(run())


# -- BackgroundJob._backoff_delay --------------------------------------------


def test_backoff_applies_exponential_growth_jitter_and_cap(monkeypatch):
    job = BackgroundJob(name="bg", backoff_base=2.0, backoff_cap=10.0)
    monkeypatch.setattr("reme.components.job.background_job.random.random", lambda: 0.5)
    assert [job._backoff_delay(attempt) for attempt in (0, 1, 2, 20)] == [2.0, 4.0, 8.0, 10.0]

    monkeypatch.setattr("reme.components.job.background_job.random.random", lambda: 0.0)
    assert job._backoff_delay(0) == 1.0
    assert job._backoff_delay(20) == 5.0

    monkeypatch.setattr("reme.components.job.background_job.random.random", lambda: 0.99)
    assert job._backoff_delay(0) == pytest.approx(2.98)
    assert job._backoff_delay(20) == 10.0


@pytest.mark.parametrize("base", [0.0, 1.0, 1e-300])
def test_backoff_remains_bounded_after_many_failures(base):
    """A long-running supervisor must not fail while calculating its next retry."""
    job = BackgroundJob(backoff_base=base, backoff_cap=10.0)
    delay = job._backoff_delay(10000)
    assert delay == 0 if base == 0 else 5.0 <= delay <= 10.0


# -- BackgroundJob supervisor loop -------------------------------------------


def test_supervisor_restarts_on_crash():
    async def run():
        call_count = 0
        stop = asyncio.Event()

        class CrashingJob(BackgroundJob):
            async def __call__(self_, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count < 3:
                    raise RuntimeError("crash")
                stop.set()

        job = CrashingJob(
            name="bg",
            supervisor=True,
            backoff_base=0.01,
            backoff_cap=0.05,
        )
        job._stop_event = stop  # pylint: disable=attribute-defined-outside-init
        await job._run_with_supervisor()
        assert call_count == 3

    asyncio.run(run())


def test_supervisor_disabled_propagates_exception():
    async def run():
        class FatalJob(BackgroundJob):
            async def __call__(self_, **kwargs):
                raise RuntimeError("fatal")

        job = FatalJob(
            name="bg",
            supervisor=False,
        )
        job._stop_event = asyncio.Event()  # pylint: disable=attribute-defined-outside-init
        with pytest.raises(RuntimeError, match="fatal"):
            await job._run_with_supervisor()

    asyncio.run(run())


def test_shutdown_task_cancels_on_timeout():
    async def run():
        async def hang_forever():
            await asyncio.sleep(999)

        job = BackgroundJob(name="bg", close_timeout=0.05)
        job._task = asyncio.create_task(hang_forever())
        await job._shutdown_task()
        assert job._task is None

    asyncio.run(run())


def test_cron_uses_configured_timezone(monkeypatch):
    from zoneinfo import ZoneInfo
    from reme.utils import timezone_utils

    seen = {}

    def zone_info(name):
        seen["timezone"] = name
        return ZoneInfo(name)

    monkeypatch.setattr(timezone_utils, "ZoneInfo", zone_info)

    job = CronJob(cron="0 0 * * *")
    job.app_context = SimpleNamespace(app_config=SimpleNamespace(timezone="America/New_York"))
    delay = job._next_fire_delay()

    assert delay > 0
    assert seen["timezone"] == "America/New_York"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_queued_job", [False, True])
async def test_threaded_job_timeout_joins_worker_before_closing_dependency(tmp_path, monkeypatch, with_queued_job):
    """Timing out a threaded job must cancel its coroutine and join its cleanup."""
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    observations = []

    class Resource(BaseComponent):
        component_type = ComponentEnum.FILE_CHUNKER

        async def _close(self):
            observations.append("resource closed")

    job_config = {"backend": "background", "supervisor": False, "use_thread_pool": True, "close_timeout": 0.05}
    jobs = {"worker": job_config}
    if with_queued_job:
        jobs["queued"] = job_config.copy()
    with R.preserve(allow_mutation=True):
        R.register(Resource, "test_threaded_resource")
        app = Application(
            workspace_dir=str(tmp_path),
            enable_logo=False,
            log_to_console=False,
            log_to_file=False,
            thread_pool_max_workers=1,
            service={"backend": "cli"},
            components={"file_chunker": {"default": {"backend": "test_threaded_resource"}}},
            jobs=jobs,
        )
    resource = app.context.components["file_chunker"]["default"]

    async def worker(_context):
        loop.call_soon_threadsafe(started.set)
        try:
            async with asyncio.timeout(1):
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            observations.append("worker cancelled")
            raise
        finally:
            await asyncio.sleep(0)
            observations.append(("worker cleaned up", resource.is_started))

    async def queued(_context):
        observations.append("queued job ran")

    monkeypatch.setattr(app.context.jobs["worker"], "_build_steps", lambda: [worker])
    if with_queued_job:
        monkeypatch.setattr(app.context.jobs["queued"], "_build_steps", lambda: [queued])
    await app.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.wait_for(app.close(), timeout=5)
        assert observations == ["worker cancelled", ("worker cleaned up", True), "resource closed"]
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_shutdown_signals_both_threaded_jobs_before_waiting_for_cleanup(tmp_path, monkeypatch):
    """The last worker to start needs its peer to stop before it can finish."""
    ready = [asyncio.Event(), asyncio.Event()]
    loop = asyncio.get_running_loop()
    released = threading.Event()
    observations = []

    class Resource(BaseComponent):
        component_type = ComponentEnum.FILE_CHUNKER

        async def _close(self):
            observations.append("resource closed")

    config = {"backend": "background", "supervisor": False, "use_thread_pool": True, "close_timeout": 0.05}
    with R.preserve(allow_mutation=True):
        R.register(Resource, "test_shared_worker_resource")
        app = Application(
            workspace_dir=str(tmp_path),
            enable_logo=False,
            log_to_console=False,
            log_to_file=False,
            thread_pool_max_workers=2,
            service={"backend": "cli"},
            components={"file_chunker": {"default": {"backend": "test_shared_worker_resource"}}},
            jobs={"first": config, "second": config.copy()},
        )

    async def first(context):
        loop.call_soon_threadsafe(ready[0].set)
        if context.stop_event.wait(timeout=5):
            released.set()

    async def second(context):
        loop.call_soon_threadsafe(ready[1].set)
        if context.stop_event.wait(timeout=5):
            observations.append(("peer stopped", released.wait(timeout=2)))

    monkeypatch.setattr(app.context.jobs["first"], "_build_steps", lambda: [first])
    monkeypatch.setattr(app.context.jobs["second"], "_build_steps", lambda: [second])
    await app.start()
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in ready)), timeout=5)
        await app.close()
        assert observations == [("peer stopped", True), "resource closed"]
    finally:
        released.set()
        await app.close()


def test_application_starts_jobs_base_stream_background_cron():
    async def run():
        order = []
        app = object.__new__(Application)
        app.context = SimpleNamespace(
            app_config=SimpleNamespace(thread_pool_max_workers=0),
            jobs={
                "cron": CronJob(cron="* * * * *", name="cron"),
                "background": BackgroundJob(name="background"),
                "stream": StreamJob(name="stream"),
                "base": BaseJob(name="base"),
            },
            thread_pool=None,
        )
        app._component_mutation_lock = asyncio.Lock()
        app._topological_order = lambda: []

        async def start_one(component):
            order.append(component.name)

        app._start_one = start_one

        await Application._start(app)
        assert order == ["base", "stream", "background", "cron"]

    asyncio.run(run())


@pytest.mark.parametrize("cls", [BaseJob, StreamJob, BackgroundJob, CronJob])
@pytest.mark.parametrize("enabled", [True, False])
def test_application_respects_job_enabled_switch(cls, enabled):
    async def run():
        app = object.__new__(Application)
        app._started_components = []
        app.logger = MagicMock()
        app.context = SimpleNamespace(thread_pool=None)
        app._component_mutation_lock = asyncio.Lock()
        context = SimpleNamespace(registry=ComponentRegistry(), metadata={})
        options = {"cron": "0 23 * * *"} if cls is CronJob else {}
        job = cls(
            enabled=enabled,
            app_context=context,
            steps=[] if enabled else [{"backend": "missing_step"}],
            **options,
        )

        try:
            await app._start_one(job)
            assert job.is_started is enabled
            assert app._started_components == ([job] if enabled else [])
            assert "enabled" not in job.kwargs
            if isinstance(job, BackgroundJob):
                assert (job._task is not None) is enabled
                assert job.enable_serve is False
            if not enabled:
                assert job.step_specs == []
        finally:
            await app._close_started_components()

        assert not job.is_started
        if isinstance(job, BackgroundJob):
            assert job._task is None

    asyncio.run(run())


@pytest.mark.parametrize("cls", [BaseJob, StreamJob, BackgroundJob, CronJob])
def test_application_rejects_disabled_job_calls(cls):
    async def run():
        app = object.__new__(Application)
        options = {"cron": "0 23 * * *"} if cls is CronJob else {}
        job = cls(name="disabled", enabled=False, **options)
        app.context = SimpleNamespace(jobs={"disabled": job})

        with pytest.raises(ValueError, match="Job 'disabled' is disabled"):
            await job()
        with pytest.raises(ValueError, match="Job 'disabled' is disabled"):
            await app.run_job("disabled")
        with pytest.raises(ValueError, match="Job 'disabled' is disabled"):
            async for _ in app.run_stream_job("disabled"):
                pytest.fail("Disabled job emitted a chunk")

    asyncio.run(run())


def test_application_can_call_non_servable_job():
    async def run():
        app = object.__new__(Application)
        job = BaseJob(name="manual", enable_serve=False)
        app.context = SimpleNamespace(jobs={"manual": job})
        response = await app.run_job("manual")
        assert response.success is True

    asyncio.run(run())


def test_application_start_failure_propagates_and_closes_started_components(tmp_path):
    async def run():
        class GoodComponent(BaseComponent):
            component_type = ComponentEnum.TOKENIZER

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.closed = False

            async def _close(self):
                self.closed = True

        class BrokenComponent(BaseComponent):
            component_type = ComponentEnum.FILE_STORE

            async def _start(self):
                raise RuntimeError("boom")

        good = GoodComponent(name="good")
        bad = BrokenComponent(name="bad")
        app = Application(workspace_dir=str(tmp_path), service={"backend": "cli"}, log_to_file=False)
        app._topological_order = lambda: [good, bad]

        with pytest.raises(RuntimeError, match="boom"):
            await app.start()

        assert good.closed is True
        assert not app._started_components

    asyncio.run(run())


@pytest.mark.parametrize("cancel_count", [1, 2])
@pytest.mark.parametrize("close_error", [None, RuntimeError, asyncio.CancelledError])
def test_cancelled_application_close_finishes_remaining_cleanup(tmp_path, cancel_count, close_error):
    """Even repeated cancellation waits for the current component before its peers."""

    async def run():
        closing = asyncio.Event()
        release = asyncio.Event()
        closed = []

        class ShutdownComponent(BaseComponent):
            component_type = ComponentEnum.FILE_CHUNKER

            async def _close(self):
                if self.name == "b":
                    closing.set()
                    await release.wait()
                closed.append(self.name)
                if self.name == "b" and close_error is not None:
                    raise close_error("component close failed")

        with R.preserve(allow_mutation=True):
            R.register(ShutdownComponent, "test_shutdown")
            app = Application(
                workspace_dir=str(tmp_path),
                enable_logo=False,
                log_to_console=False,
                log_to_file=False,
                thread_pool_max_workers=1,
                service={"backend": "cli"},
                components={"file_chunker": {name: {"backend": "test_shutdown"} for name in ("a", "b")}},
            )

        await app.start()
        pool = app.context.thread_pool
        assert pool is not None
        close_task = asyncio.create_task(app.close())
        try:
            await asyncio.wait_for(closing.wait(), timeout=5)
            for attempt in range(cancel_count):
                close_task.cancel(f"cancel {attempt}")
                await asyncio.sleep(0)
            assert not close_task.done()
            assert not closed
            assert app.is_started
            release.set()
            with pytest.raises(asyncio.CancelledError, match="cancel 0"):
                await close_task

            assert closed == ["b", "a"]
            assert all(not component.is_started for component in app.context.components["file_chunker"].values())
            assert not app.is_started
            assert app.context.thread_pool is None
            with pytest.raises(RuntimeError, match="cannot schedule new futures after shutdown"):
                pool.submit(lambda: None)
        finally:
            release.set()
            close_task.cancel()
            await asyncio.gather(close_task, return_exceptions=True)
            for component in app.context.components["file_chunker"].values():
                await component.close()
            pool.shutdown(wait=True)

    asyncio.run(run())


@pytest.mark.asyncio
async def test_job_error_metadata_preserves_status_and_causes_without_request_data(tmp_path):
    import httpx

    request = httpx.Request("POST", "https://example.test", headers={"Authorization": "secret"})
    response = httpx.Response(429, request=request, text="private response body")

    async def failing_step(context):
        context.response.metadata["earlier_step"] = "preserved"
        try:
            raise httpx.HTTPStatusError("provider unavailable", request=request, response=response)
        except httpx.HTTPStatusError as error:
            raise RuntimeError("wrapped") from error

    app_context = ApplicationContext(workspace_dir=str(tmp_path))
    job = BaseJob(name="structured-error", app_context=app_context, track_execution=True)
    app_context.jobs[job.name] = job
    job._build_steps = lambda: [failing_step]
    result = await job()
    details = result.metadata["reme.job_error"]
    assert not result.success
    assert result.answer.startswith("RuntimeError: wrapped <- HTTPStatusError:")
    assert details["type"] == "RuntimeError"
    assert details["causes"] == [{"type": "HTTPStatusError", "module": "httpx", "status_code": 429}]
    assert result.metadata["earlier_step"] == "preserved"
    assert "secret" not in str(details) and "private response body" not in str(details)
    result.model_dump_json()
    record = app_context.get_job_status()[job.name][0]
    assert record["status"] == "failed"
    assert record["error"] == result.answer

    job._build_steps = list
    following = await job()
    assert following.success
    assert "reme.job_error" not in following.metadata
    assert app_context.get_job_status()[job.name][0]["status"] == "succeeded"
    assert app_context.get_job_count(job.name) == 2


def test_job_error_metadata_handles_cyclic_and_suppressed_causes():
    from reme.components.job.base_job import _exception_details

    error = RuntimeError("outer")
    cause = TimeoutError("inner")
    error.__cause__ = cause
    cause.__cause__ = error
    assert _exception_details(error)["causes"] == [{"type": "TimeoutError", "module": "builtins"}]
    error.__cause__ = None
    error.__context__ = cause
    error.__suppress_context__ = True
    assert _exception_details(error)["causes"] == []
