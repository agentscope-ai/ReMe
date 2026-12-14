"""Execution status across job entry points, nested steps, retries, and shutdown."""

# pylint: disable=protected-access

import asyncio
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from reme import Application
from reme.components.agent.agent_wrapper import BaseAgentWrapper
from reme.jobs import BackgroundJob, CronJob, SequentialJob, StreamJob
from reme.core.context import ApplicationContext, RuntimeContext
from reme.enumeration import ChunkEnum
from reme.schema import ApplicationConfig, JobConfig, Response, StreamChunk
from reme.steps.base_step import BaseStep


class _CallbackStep(BaseStep):
    """Run a test callback through the actual Step invocation boundary."""

    async def execute(self):
        return await self.kwargs["callback"](self)


@pytest.fixture(name="context")
def _context(tmp_path):
    """Use real application state without starting services or workspace components."""
    owner = ApplicationContext(workspace_dir=str(tmp_path))
    owner.registry.register(_CallbackStep, "callback_step")
    return owner


def _job(context, cls=SequentialJob, name="test", **kwargs):
    """Register a job and let normal startup resolve any configured steps."""
    job = cls(name=name, app_context=context, **kwargs)
    context.jobs[name] = job
    return job


@pytest.mark.parametrize(
    "cls,default", [(SequentialJob, False), (StreamJob, False), (BackgroundJob, True), (CronJob, True)]
)
def test_tracking_defaults_and_explicit_overrides(context, cls, default):
    """Typed defaults select by backend, and explicit switches never leak to job inputs."""
    kwargs = {"cron": "* * * * *"} if cls is CronJob else {}
    for option in (None, not default):
        config = JobConfig(track_execution=option)
        job = _job(context, cls, **kwargs, **config.model_dump(exclude={"backend"}))
        assert job.track_execution is (default if option is None else option)
        assert "track_execution" not in job.kwargs


@pytest.mark.asyncio
async def test_foreground_tracking_is_opt_in_and_application_scoped(context):
    """Untracked calls leave no history, while tracked calls remain application-local."""
    job = _job(context)
    await job()
    assert context.history.get_job_status() == {}
    job.track_execution = True
    app = object.__new__(Application)
    app.context = context
    assert (await app.run_job("test")).success
    record = context.history.get_job_status()["test"][0]
    assert record["status"] == "succeeded"
    assert record["finished_at"] >= record["started_at"]
    assert not ApplicationContext().history.get_job_status()
    assert context.history.get_job_count("test") == 2


@pytest.mark.asyncio
async def test_nested_steps_report_live_path_and_restore_parent(context):
    """A watcher exposes its handler while active and then returns to its waiting step."""
    observations = []

    async def child(step):
        observations.append(context.history.get_job_status()["test"][0])
        assert step.context.data == {"request": "value"}

    async def parent(step):
        before = context.history.get_job_status()["test"][0]
        await step.dispatch_steps([{"backend": "callback_step", "callback": child}])
        after = context.history.get_job_status()["test"][0]
        assert before["step_path"] == after["step_path"] == ["callback_step"]
        assert before["step_started_at"] == after["step_started_at"]

    job = _job(context, track_execution=True, steps=[{"backend": "callback_step", "callback": parent}])
    await job.start()
    await job(request="value")
    assert observations[0]["step_path"] == ["callback_step", "callback_step"]
    assert observations[0]["status"] == "running"
    record = context.history.get_job_status()["test"][0]
    assert record["step_path"] == []
    assert record["step_started_at"] is None
    assert record["failed_step"] is None
    # Snapshots remain detached after the underlying execution has ended.
    assert observations[0]["finished_at"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_error", [True, False])
async def test_failure_retains_innermost_step_for_exceptions_and_failed_responses(context, raise_error):
    """Both error channels identify the child, without replacing it with the parent path."""

    async def child(step):
        if raise_error:
            raise ValueError("failed child")
        step.context.response.success = False
        step.context.response.answer = "failed child"

    async def parent(step):
        await step.dispatch_steps([{"backend": "callback_step", "callback": child}])

    job = _job(context, track_execution=True, steps=[{"backend": "callback_step", "callback": parent}])
    await job.start()
    response = await job()
    assert not response.success
    record = context.history.get_job_status()["test"][0]
    assert record["status"] == "failed"
    assert record["failed_step"] == ["callback_step", "callback_step"]
    assert "failed child" in record["error"]
    assert record["step_path"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["recovered", "parent_failed", "sibling_failed", "wrapped_child_failed"])
async def test_recovered_step_errors_do_not_hide_the_actual_terminal_failure(context, outcome):
    """Caught child errors cannot leave a stale failure path on success or a later failure."""

    async def fail(_step):
        raise ValueError("child failed")

    context.registry.register(_CallbackStep, "first_step")
    context.registry.register(_CallbackStep, "second_step")

    async def parent(step):
        try:
            await step.dispatch_steps([{"backend": "first_step", "callback": fail}])
        except ValueError as exc:
            if outcome == "wrapped_child_failed":
                raise RuntimeError("parent wrapped the child error") from exc
        if outcome == "parent_failed":
            raise RuntimeError("parent failed independently")
        if outcome == "sibling_failed":
            await step.dispatch_steps([{"backend": "second_step", "callback": fail}])

    job = _job(context, track_execution=True, steps=[{"backend": "callback_step", "callback": parent}])
    await job.start()
    response = await job()
    record = context.history.get_job_status()["test"][0]
    expected = {
        "recovered": None,
        "parent_failed": ["callback_step"],
        "sibling_failed": ["callback_step", "second_step"],
        "wrapped_child_failed": ["callback_step", "first_step"],
    }
    assert response.success is (outcome == "recovered")
    assert record["failed_step"] == expected[outcome]


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_recovered_response_failure_does_not_own_a_later_failure(context, nested):
    """A successful recovery clears the obsolete path before the final failure."""
    for name in ("recovered_failure", "recovery", "terminal_failure"):
        context.registry.register(_CallbackStep, name)

    async def fail(step):
        step.context.response.success = False
        step.context.response.answer = step.backend

    async def recover(step):
        step.context.response.success = True

    steps = [
        {"backend": "recovered_failure", "callback": fail},
        {"backend": "recovery", "callback": recover},
        {"backend": "terminal_failure", "callback": fail},
    ]

    async def parent(step):
        await step.dispatch_steps(steps)

    job = _job(
        context,
        track_execution=True,
        steps=[{"backend": "callback_step", "callback": parent}] if nested else steps,
    )
    await job.start()
    assert not (await job()).success
    record = context.history.get_job_status()["test"][0]
    assert record["error"] == "terminal_failure"
    assert record["failed_step"] == (["callback_step"] if nested else []) + ["terminal_failure"]


@pytest.mark.asyncio
async def test_stream_failure_records_status_and_preserves_error_done_protocol(context):
    """ERROR plus DONE remains the client contract even when the exception is handled."""

    async def fail(_step):
        raise RuntimeError("stream failed")

    job = _job(context, StreamJob, track_execution=True, steps=[{"backend": "callback_step", "callback": fail}])
    await job.start()
    app = object.__new__(Application)
    app.context = context
    chunks = [chunk async for chunk in app.run_stream_job("test")]
    assert [chunk.chunk_type for chunk in chunks] == [ChunkEnum.ERROR, ChunkEnum.DONE]
    assert chunks[-1].done
    record = context.history.get_job_status()["test"][0]
    assert record["status"] == "failed"
    assert record["error"] == "RuntimeError: stream failed"
    assert record["failed_step"] == ["callback_step"]


@pytest.mark.asyncio
@pytest.mark.parametrize("will_retry", [True, False])
async def test_chat_error_chunks_match_execution_status_without_changing_stream(context, will_retry):
    """A terminal ERROR is a failed run even when ChatStep returns normally."""

    class ErrorAgent(BaseAgentWrapper):
        """Model terminal and recoverable provider notifications without an external service."""

        async def reply(self, inputs, **kwargs):
            raise AssertionError("stream only")

        async def reply_stream(self, inputs, **kwargs):
            yield StreamChunk(chunk_type=ChunkEnum.ERROR, chunk="provider failed", metadata={"will_retry": will_retry})
            yield StreamChunk(chunk_type=ChunkEnum.CONTENT, chunk="partial or recovered")
            yield StreamChunk(
                chunk_type=ChunkEnum.REPLY_END,
                event="end",
                status="completed" if will_retry else "failed",
                chunk={
                    key: value
                    for key, value in self._reply_result(
                        session_id="stub",
                        result="partial or recovered",
                        raw={},
                        status="completed" if will_retry else "failed",
                        error=None if will_retry else "provider failed",
                    ).items()
                    if key != "events"
                },
            )

    context.components["agent_wrapper"] = {"default": ErrorAgent()}
    job = _job(context, StreamJob, track_execution=True, steps=[{"backend": "chat_step"}])
    await job.start()
    queue = asyncio.Queue()
    await job(query="hello", stream_queue=queue)
    chunks = [queue.get_nowait() for _ in range(queue.qsize())]
    assert [chunk.chunk_type for chunk in chunks] == [
        ChunkEnum.ERROR,
        ChunkEnum.CONTENT,
        ChunkEnum.REPLY_END,
        ChunkEnum.DONE,
    ]
    record = context.history.get_job_status()["test"][0]
    assert record["status"] == ("succeeded" if will_retry else "failed")
    assert record["error"] == (None if will_retry else "provider failed")
    assert record["failed_step"] == (None if will_retry else ["chat_step"])


@pytest.mark.asyncio
async def test_late_child_step_exit_cannot_reopen_a_completed_record(context):
    """Cleanup from a child task cannot restore a step path after the Job has ended."""
    entered, release = asyncio.Event(), asyncio.Event()
    tasks = []

    async def child(_step):
        entered.set()
        await release.wait()
        raise RuntimeError("child finished after its job")

    async def parent(step):
        tasks.append(
            asyncio.create_task(
                _CallbackStep(app_context=context, backend="child_step", callback=child)(step.context),
            ),
        )
        await entered.wait()

    job = _job(context, track_execution=True, steps=[{"backend": "callback_step", "callback": parent}])
    await job.start()
    try:
        assert (await job()).success
        completed = context.history.get_job_status()["test"][0]
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        assert context.history.get_job_status()["test"][0] == completed
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_same_name_concurrent_runs_and_cancellation_are_isolated(context):
    """Cancelling one invocation leaves its sibling's live step and result intact."""

    async def block(step):
        step.context["entered"].set()
        await step.context["release"].wait()

    job = _job(context, track_execution=True, steps=[{"backend": "callback_step", "callback": block}])
    await job.start()
    entered = [asyncio.Event(), asyncio.Event()]
    release = asyncio.Event()
    tasks = [asyncio.create_task(job(entered=event, release=release)) for event in entered]
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), 2)
        records = context.history.get_job_status()["test"]
        assert len({record["id"] for record in records}) == 2
        assert all(record["step_path"] == ["callback_step"] for record in records)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        records = context.history.get_job_status()["test"]
        assert [record["status"] for record in records] == ["running", "cancelled"]
        release.set()
        await tasks[1]
        assert [record["status"] for record in context.history.get_job_status()["test"]] == ["succeeded", "cancelled"]
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("child_tracked", [True, False])
async def test_nested_job_has_its_own_tracking_switch(context, child_tracked):
    """An untracked child cannot overwrite its tracked caller's current step."""

    async def child(step):
        assert (step.context.job_execution is not None) is child_tracked
        assert context.history.get_job_status("parent")["parent"][0]["step_path"] == ["callback_step"]

    child_job = _job(
        context,
        name="child",
        track_execution=child_tracked,
        steps=[{"backend": "callback_step", "callback": child}],
    )
    await child_job.start()

    async def parent(step):
        await step.run_job("child")

    parent_job = _job(
        context,
        name="parent",
        track_execution=True,
        steps=[{"backend": "callback_step", "callback": parent}],
    )
    await parent_job.start()
    assert (await parent_job()).success
    assert bool(context.history.get_job_status("child")["child"]) is child_tracked


@pytest.mark.asyncio
async def test_background_restarts_have_separate_records_and_graceful_stop(context):
    """Supervisor attempts are recorded once each, and cooperative shutdown is stopped."""
    attempts = 0
    entered = asyncio.Event()

    async def body(step):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("restart me")
        entered.set()
        await step.context.stop_event.wait()

    job = _job(context, BackgroundJob, steps=[{"backend": "callback_step", "callback": body}])
    job._wait_or_stop = AsyncMock()
    await job.start()
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert [record["status"] for record in context.history.get_job_status()["test"]] == ["running", "failed"]
    finally:
        await job.close()
    assert [record["status"] for record in context.history.get_job_status()["test"]] == ["stopped", "failed"]
    assert context.history.get_job_count("test") == 2


@pytest.mark.asyncio
async def test_custom_background_body_is_tracked_by_supervisor(context):
    """Overriding _run gets lifecycle tracking and a step-aware runtime context."""

    async def body(step):
        assert step.context.job_execution is not None
        assert context.history.get_job_status()["test"][0]["step_path"] == ["custom_step"]
        step.context.response.success = False
        step.context.response.answer = "custom failure"

    class CustomJob(BackgroundJob):
        """Simulate an extension providing its own job body."""

        async def _run(self, runtime):
            await _CallbackStep(app_context=context, backend="custom_step", callback=body)(runtime)
            return runtime.response

    job = _job(context, CustomJob)
    await job.start()
    try:
        await asyncio.wait_for(job._task, 2)
        record = context.history.get_job_status()["test"][0]
        assert record["status"] == "failed"
        assert record["error"] == "custom failure"
        assert record["failed_step"] == ["custom_step"]
        assert context.history.get_job_count("test") == 1
    finally:
        await job.close()


@pytest.mark.asyncio
async def test_custom_background_super_call_preserves_runtime_overrides(context):
    """The supervisor's wrapper must not replace arguments supplied by an overridden body."""
    response = Response()
    queue = asyncio.Queue()

    async def body(step):
        assert step.context["value"] == "from-body"
        assert step.context.response is response
        assert step.context.stream_queue is queue
        assert step.context.arguments == {"value": "from-body"}

    class CustomJob(BackgroundJob):
        """An extension can still specialize inputs before invoking the configured steps."""

        async def __call__(self, **kwargs):
            return await super().__call__(value="from-body", response=response, stream_queue=queue)

    job = _job(context, CustomJob, value="from-config", steps=[{"backend": "callback_step", "callback": body}])
    await job.start()
    try:
        await asyncio.wait_for(job._task, 2)
        records = context.history.get_job_status()["test"]
        assert len(records) == 1
        assert records[0]["status"] == "succeeded"
        assert context.history.get_job_count("test") == 1
    finally:
        await job.close()


@pytest.mark.asyncio
async def test_nested_background_call_has_its_own_context_and_record(context):
    seen = []

    class NestedJob(BackgroundJob):
        async def _run(self, runtime):
            seen.append(runtime)
            if runtime["level"] == 0:
                await self(level=1)
                assert runtime["level"] == 0
                assert RuntimeContext().job_execution is runtime.job_execution
            return runtime.response

    job = _job(context, NestedJob, level=0)
    await job.start()
    try:
        await asyncio.wait_for(job._task, 2)
        outer, inner = seen
        assert outer.stop_event is inner.stop_event is job._stop_event
        assert outer.response is not inner.response
        assert outer.job_execution.id != inner.job_execution.id
        assert context.history.get_job_count("test") == 2
        assert [record["status"] for record in context.history.get_job_status()["test"]] == ["succeeded", "succeeded"]
    finally:
        await job.close()


@pytest.mark.asyncio
async def test_cron_records_triggers_not_scheduler_and_continues_after_failure(context):
    """Waiting creates no run, while each trigger gets a terminal result and fresh steps."""
    triggers = 0
    waits = 0

    async def body(_step):
        nonlocal triggers
        triggers += 1
        if triggers == 1:
            raise ValueError("first trigger failed")

    job = _job(context, CronJob, cron="* * * * *", steps=[{"backend": "callback_step", "callback": body}])

    async def wait(_delay):
        nonlocal waits
        waits += 1
        if waits == 1:
            assert context.history.get_job_status() == {"test": []}
        elif waits == 3:
            job._stop_event.set()

    job._wait_or_stop = wait
    job._next_fire_delay = lambda: 0
    await job.start()
    try:
        await asyncio.wait_for(job._task, 2)
        records = context.history.get_job_status()["test"]
        assert [record["status"] for record in records] == ["succeeded", "failed"]
        assert records[1]["failed_step"] == ["callback_step"]
        assert context.history.get_job_count("test") == 2
    finally:
        await job.close()


@pytest.mark.asyncio
async def test_cron_runs_independent_phases_with_fresh_contexts(context):
    runs = []
    waits = 0

    async def initialize(step):
        assert len(runs) % 3 == 0
        runs.append(step)

    async def body(step):
        assert len(runs) % 3 != 0
        assert step.context.data == {"source": "configured"}
        assert step.context.response.answer == ""
        step.context["visited"] = True
        step.context.response.answer = "done"
        runs.append(step)

    job = _job(
        context,
        CronJob,
        cron="*/5 * * * *",
        source="configured",
        init_steps=[{"backend": "callback_step", "callback": initialize}],
        steps=[{"backend": "callback_step", "callback": body}],
    )

    async def wait(_delay):
        nonlocal waits
        waits += 1
        assert len(runs) == waits
        if waits % 3 == 0:
            job._stop_event.set()

    job._wait_or_stop = wait
    for starts in (1, 2):
        await job.start()
        try:
            await asyncio.wait_for(job._task, 2)
            assert len(context.history.get_job_status()["test"]) == len(runs) == starts * 3
        finally:
            await job.close()
    assert len({id(step.context) for step in runs}) == len({id(step) for step in runs}) == 6


@pytest.mark.asyncio
async def test_cron_coalesces_wakes_while_waiting_for_group(context):
    entered, release, refreshed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def initialize(_step):
        entered.set()
        await release.wait()
        calls.append("init")

    async def refresh(_step):
        calls.append("refresh")
        refreshed.set()

    options = {"cron": "0 0 1 1 *", "lock_group": "indexes"}
    first = _job(context, CronJob, init_steps=[{"backend": "callback_step", "callback": initialize}], **options)
    second = _job(
        context,
        CronJob,
        name="refresh",
        wake_on="write",
        steps=[{"backend": "callback_step", "callback": refresh}],
        **options,
    )
    async with asyncio.timeout(2), first, second:
        await entered.wait()
        second._wake.set()
        while not second._running.locked():
            await asyncio.sleep(0)
        second._wake.set()
        assert not calls
        assert context.history.get_job_count("refresh") == 0
        release.set()
        await refreshed.wait()
        await asyncio.sleep(0)
        assert calls == ["init", "refresh"]
        assert not second._wake.is_set()


@pytest.mark.asyncio
async def test_nested_group_fails_fast_and_releases_lock(context):
    async def invoke(step):
        await step.run_job("child")

    child = _job(context, name="child", lock_group="shared")
    parent = _job(context, lock_group="shared", steps=[{"backend": "callback_step", "callback": invoke}])
    async with asyncio.timeout(2), child, parent:
        result = await parent()
        assert not result.success and "deadlock" in result.answer
        assert (await child()).success


@pytest.mark.asyncio
async def test_deferred_job_can_reenter_group_after_parent_releases_it(context):
    start = asyncio.Event()

    async def deferred():
        await start.wait()
        return await child()

    child = _job(context, lock_group="shared")
    async with asyncio.timeout(2), child:
        async with context.job_guard("shared"):
            task = asyncio.create_task(deferred())
        async with context.job_guard("shared"):
            start.set()
            await asyncio.sleep(0)
            assert not task.done()
        assert (await task).success


@pytest.mark.asyncio
async def test_manual_cron_selects_one_phase_and_its_session_grants(context):
    async def body(step):
        assert step.context.arguments == {}
        step.context.response.answer = step.tool_limits["marker"]

    steps = [{"backend": "callback_step", "callback": body}]
    job = _job(
        context,
        CronJob,
        cron="0 0 1 1 *",
        parameters={"type": "object", "additionalProperties": False},
        steps=steps,
        init_steps=steps,
    )
    context.schedule_cron = False
    async with job:
        grants = {"test": [{"marker": "regular"}, {"marker": "boot"}]}
        assert (await job(_session_step_grants=grants)).answer == "regular"
        assert (await job(phase="init", _session_step_grants=grants)).answer == "boot"
        assert not (await job(phase="both")).success
        assert not (await job(phase="scheduled", extra=True)).success
        assert context.history.get_job_count("test") == 3
    empty = _job(context, CronJob, cron="* * * * *")
    assert "no init_steps" in (await empty(phase="init")).answer


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "response"])
async def test_cron_retries_failed_initialization_before_scheduling(context, failure):
    """A failed response allows later Steps to run. Both failure forms reach the supervisor."""
    attempts = []
    finished = []
    waits = 0

    async def initialize(step):
        attempts.append(step)
        assert step.context.response.success
        if len(attempts) == 1:
            if failure == "exception":
                raise ValueError("init failed")
            step.context.response.success = False
            step.context.response.answer = "init failed"

    async def finish(step):
        finished.append(step)

    job = _job(
        context,
        CronJob,
        cron="* * * * *",
        init_steps=[
            {"backend": "callback_step", "callback": initialize},
            {"backend": "callback_step", "callback": finish},
        ],
    )

    def next_delay():
        assert len(attempts) == 2 and len(finished) == (2 if failure == "response" else 1)
        return 0

    async def wait(_delay):
        nonlocal waits
        waits += 1
        if waits == 1:
            assert len(attempts) == 1 and len(finished) == (1 if failure == "response" else 0)
            record = context.history.get_job_status()["test"][0]
            assert record["status"] == "failed"
            assert record["failed_step"] == ["callback_step"]
            assert "init failed" in record["error"]
        else:
            job._stop_event.set()

    job._next_fire_delay = next_delay
    job._wait_or_stop = wait
    await job.start()
    try:
        await asyncio.wait_for(job._task, 2)
        assert waits == 2
        assert attempts[0] is not attempts[1]
        assert [record["status"] for record in context.history.get_job_status()["test"]] == ["succeeded", "failed"]
    finally:
        await job.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["", "missing_step"])
async def test_cron_rejects_invalid_steps_before_spawning_scheduler(context, backend):
    """Invalid Step registrations fail startup without leaving a running task."""
    job = _job(context, CronJob, cron="* * * * *", init_steps=[{"backend": backend}])
    with pytest.raises(ValueError, match="backend"):
        await job.start()
    assert job._task is None
    assert not job.is_started


@pytest.mark.asyncio
@pytest.mark.parametrize("cooperative", [True, False])
async def test_cron_shutdown_during_initialization_never_starts_schedule(context, cooperative):
    """Initialization uses the background stop signal and cancellation cleanup."""
    entered = asyncio.Event()
    exited = asyncio.Event()

    async def initialize(step):
        entered.set()
        try:
            await (step.context.stop_event.wait() if cooperative else asyncio.Event().wait())
        finally:
            exited.set()

    async def unexpected(_step):
        pytest.fail("shutdown must stop the initialization chain")

    job = _job(
        context,
        CronJob,
        cron="* * * * *",
        close_timeout=0.01,
        init_steps=[
            {"backend": "callback_step", "callback": initialize},
            {"backend": "callback_step", "callback": unexpected},
        ],
    )
    job._next_fire_delay = lambda: pytest.fail("shutdown must not start the schedule")
    await job.start()
    try:
        await asyncio.wait_for(entered.wait(), 2)
    finally:
        await job.close()
    assert exited.is_set()
    assert job._task is None
    assert job.step_specs == []
    assert context.history.get_job_status()["test"][0]["status"] == ("stopped" if cooperative else "cancelled")


@pytest.mark.parametrize(
    "option",
    ["run_on_start", "fail_fast_init", "use_thread_pool", "backoff_base", "backoff_cap", "attempt_reset_after"],
)
def test_removed_options_cannot_become_step_inputs(option):
    with pytest.raises(ValidationError, match=option):
        JobConfig(backend="cron", **{option: False})
    with pytest.raises(ValueError, match=option):
        CronJob(cron="* * * * *", **{option: False})


def test_init_steps_are_cron_only_and_serving_is_opt_in():
    assert not JobConfig(backend="cron").enable_serve
    assert "init_steps" not in JobConfig(backend="base").model_dump()
    assert JobConfig(backend="cron", init_steps=[{"backend": "version_step"}]).init_steps[0].backend == "version_step"
    with pytest.raises(ValidationError, match="init_steps"):
        JobConfig(backend="base", init_steps=[])
    with pytest.raises(ValueError, match="init_steps"):
        BackgroundJob(init_steps=[])
    with pytest.raises(ValueError, match="phase"):
        CronJob(cron="* * * * *", parameters={"properties": {"phase": {}}})
    with pytest.raises(ValidationError, match="lock_group"):
        JobConfig(backend="cron", lock_group="  ")


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, 2])
async def test_retention_preserves_running_records_and_snapshots_are_detached(context, limit):
    """Only completed records count towards the cap, and clients cannot mutate stored paths."""
    context.app_config.job_history_limit = limit
    active = context.history.start_job_execution("test")
    context.history.enter_job_step(active, "waiting")
    job = _job(context, track_execution=True)
    for _ in range(4):
        await job()
    records = context.history.get_job_status(limit=20)["test"]
    assert len(records) == limit + 1
    assert records[-1]["status"] == "running"
    records[-1]["step_path"].append("tampered")
    assert context.history.get_job_status(status="running")["test"][0]["step_path"] == ["waiting"]
    context.history.finish_job_execution("test", active, "cancelled")
    assert len(context.history.get_job_status()["test"]) == limit
    assert context.history.get_job_count("test") == 5


@pytest.mark.parametrize("tracked", [True, False])
def test_concurrent_starts_count_every_call_independently_of_retained_history(context, tracked):
    """Worker threads share one atomic count even with optional and bounded execution records."""
    context.app_config.job_history_limit = 2
    job = _job(context, track_execution=tracked)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: asyncio.run(job()), range(32)))
    assert context.history.get_job_count("test") == 32
    assert len(context.history.get_job_status("test")["test"]) == (2 if tracked else 0)


@pytest.mark.asyncio
async def test_default_query_job_works_through_http_and_step_internal_calls(context):
    """The default config/registration produce a structured foreground query without self-history."""
    from reme.config import resolve_app_config

    config = resolve_app_config(config="studio", log_config=False)["jobs"]["service_info"]
    query = _job(context, name="service_info", **config)
    await query.start()
    work = _job(context, name="work", track_execution=True)
    await work()
    result = await query(fields=["job_status"], job_filter={"name": "work", "status": "succeeded", "limit": 1})
    assert result.success and result.answer["job_status"]["work"][0]["status"] == "succeeded"
    assert "service_info" not in context.history.get_job_status()


@pytest.mark.parametrize("kwargs", [{"limit": 0}, {"limit": True}, {"limit": "1"}, {"status": "unknown"}])
def test_query_rejects_invalid_filters(context, kwargs):
    """Direct callers receive the same validation as the service's documented schema."""
    with pytest.raises(ValueError):
        context.history.get_job_status(**kwargs)
    with pytest.raises(KeyError, match="not found"):
        context.history.get_job_status(name="missing")


def test_retention_limit_is_validated_by_application_config():
    """A negative retention limit cannot silently slice histories incorrectly."""
    with pytest.raises(ValidationError):
        ApplicationConfig(job_history_limit=-1)
