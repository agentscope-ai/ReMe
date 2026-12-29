"""Run schedules against ordinary jobs; keep probes independent of external clocks and services."""

import asyncio
import sys
from datetime import UTC, datetime, timedelta

import pytest
from reme_app import Application, BaseComponent, BaseStep, Request, register


class Input(Request):
    value: str = "default"


class Required(Request):
    value: str


@register("record")
class Record(BaseStep):
    input_model = Input

    async def execute(self, ctx):
        app, value = ctx.app, ctx.request.value
        app.started_calls.put_nowait((ctx.execution, value))
        if value in {"hold", "catch"}:
            try:
                await app.release.wait()
            except asyncio.CancelledError:
                if value != "catch":
                    raise
            finally:
                app.cleaned.set()
        elif value == "error":
            raise ValueError("job failed")
        elif value == "nested":
            return (await app.call("check")).metadata["error"]["code"]
        return value


@register("required")
class RequiredStep(Record):
    input_model = Required


@register("listener")
class Listener(BaseComponent):
    component_type = "listener"

    async def _start(self):
        self.inbox = asyncio.Queue()
        self.stream = asyncio.create_task(self.consume())

    async def consume(self):
        app = self.app
        assert isinstance(app, Application)
        while True:
            await self.inbox.get()
            app.events.publish("message")

    async def _close(self):
        self.stream.cancel()
        await asyncio.gather(self.stream, return_exceptions=True)


def job(**extra):
    return {"steps": [{"backend": "record"}], **extra}


class Demo(Application):
    app_name = "schedule-test"
    backends = (sys.modules[__name__],)

    def __init__(self, **kwargs):
        self.release = asyncio.Event()
        self.cleaned = asyncio.Event()
        self.started_calls = asyncio.Queue()
        super().__init__(**kwargs)

    async def next_call(self):
        return await asyncio.wait_for(self.started_calls.get(), 2)


def make_app(*, scheduler=True, **schedule):
    return Demo(
        scheduler=scheduler,
        jobs={
            "check": job(lock_group="refresh"),
            "manual": job(lock_group="refresh"),
            "other": job(),
            "initial": job(defaults={"value": "own default"}),
        },
        schedules={"poll": {"job": "check", **schedule}},
    )


def job_event(app, kind, name):
    seen = asyncio.Event()

    async def notify(event):
        if event.origin["job"] == name:
            seen.set()

    app.events.subscribe(kind, notify)
    return seen


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"on_start": True},
        {"cron": "*/5 * * * *", "interval_seconds": 1},
        {"interval_seconds": 0},
        {"interval_seconds": float("inf")},
        {"interval_seconds": -1},
        {"wake_on": "event", "coalesce_seconds": -1},
        {"wake_on": "event", "timezone": "Unknown/Place"},
        {"cron": "0 0 31 2 *"},
        {"interval_seconds": 1, "lock_group": "wrong_place"},
        {"interval_seconds": 1, "task": "direct"},
    ],
)
def test_invalid_schedule_is_rejected_before_startup(settings):
    with pytest.raises(ValueError, match="poll"):
        make_app(**settings)


@pytest.mark.parametrize("extra", [{"retry": 3}, {"mode": "stream"}, {"mode": "cron"}, {"mode": "background"}])
def test_job_has_no_retry_or_specialized_types(extra):
    with pytest.raises(ValueError, match="check"):
        Demo(jobs={"check": job(**extra)})


def test_cron_uses_local_time_and_fixed_interval_keeps_its_anchor():
    # 10:03:12 local. Cron aligns to 10:05. The interval first runs at 10:08:12.
    start = datetime(2026, 12, 25, 2, 3, 12, tzinfo=UTC)
    cron = make_app(cron="5 10 * * *", timezone="Asia/Shanghai", wake_on="wake").schedules.timers["poll"]
    assert cron.following(start) == start.replace(minute=5, second=0)
    interval = make_app(interval_seconds=300).schedules.timers["poll"]
    interval.next_run = interval.following(start)
    assert interval.next_run == start + timedelta(minutes=5)
    interval.advance(start + timedelta(minutes=17), True)
    assert interval.skipped == 2
    assert interval.next_run == start + timedelta(minutes=20)
    interval.advance(start + timedelta(minutes=18), False)
    assert interval.next_run == start + timedelta(minutes=20)


def test_startup_job_requires_its_own_complete_input():
    with pytest.raises(ValueError, match=r"schedules.poll.on_start"):
        Demo(
            jobs={"check": job(), "required": {"steps": [{"backend": "required"}]}},
            schedules={
                "poll": {
                    "job": "check",
                    "params": {"value": "regular"},
                    "on_start": "required",
                    "wake_on": "wake",
                }
            },
        )


@pytest.mark.parametrize(("on_start", "expected"), [(True, "regular"), ("initial", "own default")])
async def test_startup_uses_the_selected_jobs_arguments(on_start, expected):
    async with make_app(on_start=on_start, params={"value": "regular"}, wake_on="wake") as app:
        record, value = await app.next_call()
        assert value == expected
        assert record["phase"] == "init"
        app.events.publish("wake", value="event payload")
        triggered, value = await app.next_call()
        assert triggered["job"] == "check"
        assert value == "regular"


async def test_only_enabled_schedules_start_and_local_calls_do_not_start_them():
    off = {"job": "off", "on_start": "init", "wake_on": "message"}
    active = {"job": "active", "on_start": "init", "wake_on": "message"}
    async with Demo(
        scheduler=True,
        jobs={"off": job(enabled=False), "active": job(), "init": job()},
        schedules={"disabled_job": off, "disabled_schedule": {**active, "enabled": False}},
    ) as app:
        assert all(t.describe()["state"] == "disabled" for t in app.schedules.timers.values())
        assert not app.events.listeners["message"]
        assert (await app.call("active")).success
        record, _ = await app.next_call()
        assert record["phase"] == "call"
        assert app.started_calls.empty()
    async with make_app(on_start=True, interval_seconds=1, scheduler=False) as app:
        assert (await app.call("check")).success
        record, _ = await app.next_call()
        assert record["phase"] == "call"
        assert app.started_calls.empty()
        assert app.schedules.timers["poll"].loop is None


async def test_initial_failure_is_recorded_without_retry_and_next_tick_still_runs():
    async with Demo(
        scheduler=True,
        jobs={"init": job(defaults={"value": "error"}), "check": job()},
        schedules={"poll": {"job": "check", "on_start": "init", "interval_seconds": 60}},
    ) as app:
        timer = app.schedules.timers["poll"]
        failed = job_event(app, "job.failed", "init")
        await app.next_call()
        await asyncio.wait_for(failed.wait(), 2)
        assert timer.last_run is not None
        assert not timer.last_run["success"]
        assert timer.last_run["phase"] == "init"
        assert app.job_manager.history.stats("init")["total"] == 1
        assert timer.next_run is not None
        assert timer.next_run > datetime.now(UTC)
        timer.next_run = datetime.now(UTC)
        finished = job_event(app, "job.succeeded", "check")
        timer.changed.set()
        await app.next_call()
        await asyncio.wait_for(finished.wait(), 2)
        assert timer.last_run["phase"] == "scheduled"
        assert timer.last_run["success"]
        assert app.job_manager.history.stats("init")["total"] == 1


@pytest.mark.parametrize("interval", [None, 3600])
async def test_notifications_are_coalesced_even_during_execution(interval):
    async with make_app(
        wake_on="message", coalesce_seconds=0.03, interval_seconds=interval, params={"value": "hold"}
    ) as app:
        timer = app.schedules.timers["poll"]
        for _ in range(20):
            app.events.publish("message")
        first, _ = await app.next_call()
        original = timer.next_run
        assert (original is None) == (interval is None)
        assert first["phase"] == "scheduled"
        for _ in range(20):
            app.events.publish("message")
        await app.events.queue.join()
        assert app.started_calls.empty()
        app.release.set()
        second, _ = await app.next_call()
        assert first["execution_id"] != second["execution_id"]
        assert timer.next_run == original
        assert app.job_manager.history.stats("check")["total"] == 2
    assert not app.events.listeners["message"]
    assert app.events.worker is None


async def test_earlier_tick_consumes_a_pending_wake_and_restart_does_not_replay():
    async with make_app(interval_seconds=3600, wake_on="change", coalesce_seconds=20) as app:
        timer = app.schedules.timers["poll"]
        app.events.publish("change")
        await app.events.queue.join()
        deadline = timer.wake_at
        assert deadline is not None
        app.events.publish("change")
        await app.events.queue.join()
        assert timer.wake_at == deadline
        timer.next_run = datetime.now(UTC)
        timer.changed.set()
        await app.next_call()
        assert timer.wake_at is None
        old_loop = timer.loop
        timer.next_run = datetime.now(UTC) - timedelta(days=1)
        await app.schedules.restart("check")
        await asyncio.sleep(0)
        assert timer.loop is not old_loop
        assert timer.next_run is not None
        assert timer.next_run > datetime.now(UTC)
        assert app.started_calls.empty()
        assert len(app.events.listeners["change"]) == 1


async def test_manual_busy_nested_busy_and_release_after_failure():
    async with make_app(wake_on="wake") as app:
        running = asyncio.create_task(app.call("check", value="hold"))
        await app.next_call()
        for name in ("check", "manual"):
            reply = await asyncio.wait_for(app.call(name), 1)
            assert reply.metadata["error"]["code"] == "busy"
        assert (await app.call("other")).success
        app.release.set()
        assert (await running).success
        assert app.cleaned.is_set()
        assert (await asyncio.wait_for(app.call("manual", value="nested"), 1)).answer == "busy"
        assert not (await app.call("manual", value="error")).success
        assert (await app.call("check")).success


@pytest.mark.parametrize("trigger", ["wake", "interval", "startup"])
async def test_automatic_calls_wait_for_group_without_overlapping(trigger):
    app = make_app(scheduler=False, interval_seconds=3600, wake_on="wake", on_start=trigger == "startup")
    async with app:
        running = asyncio.create_task(app.call("manual", value="hold"))
        await app.next_call()
        started = job_event(app, "job.started", "check")
        app.schedules.start()
        timer = app.schedules.timers["poll"]
        if trigger == "wake":
            app.events.publish("wake")
        elif trigger == "interval":
            await asyncio.sleep(0)
            timer.next_run = datetime.now(UTC)
            timer.changed.set()
        await asyncio.wait_for(started.wait(), 2)
        assert app.started_calls.empty()
        app.release.set()
        await running
        record, _ = await app.next_call()
        assert app.cleaned.is_set()
        assert record["schedule_name"] == "app.poll"


async def test_cancel_waiting_execution_preserves_the_timer_and_lock_owner():
    async with make_app(wake_on="wake") as app:
        active = asyncio.create_task(app.call("manual", value="hold"))
        await app.next_call()
        history = app.job_manager.history
        cancelled_ids = set()
        for _ in range(2):
            started = job_event(app, "job.started", "check")
            cancelled = job_event(app, "job.cancelled", "check")
            app.events.publish("wake")
            await asyncio.wait_for(started.wait(), 2)
            record = next(r for r in history.active.values() if r["job"] == "check")
            reply = await app.call(
                "manage_jobs",
                action="cancel",
                name="check",
                execution_id=record["execution_id"],
                expected_worker_id=app.worker_id,
            )
            assert reply.success
            await asyncio.wait_for(cancelled.wait(), 2)
            assert record["state"] == "cancelled"
            cancelled_ids.add(record["request_id"])
            assert not active.done()
            assert app.started_calls.empty()
        app.release.set()
        assert (await active).success
        app.events.publish("wake")
        latest, _ = await app.next_call()
        assert len(cancelled_ids) == 2
        assert latest["request_id"] not in cancelled_ids


async def test_component_owns_the_listener_and_pausing_drops_the_subscription():
    async with Demo(
        scheduler=True,
        jobs={"check": job()},
        components={"listener": {"default": {"backend": "listener"}}},
        schedules={"poll": {"job": "check", "wake_on": "message"}},
    ) as app:
        component = await app.graph.get("listener", "default")
        stream = component.stream
        component.inbox.put_nowait("first")
        await app.next_call()
        await app.schedules.set_paused("check", True)
        assert not app.events.listeners["message"]
        await app.schedules.set_paused("check", False)
        app.schedules.start()
        assert component.stream is stream
        assert len(app.events.listeners["message"]) == 1
        component.inbox.put_nowait("second")
        await app.next_call()
        assert app.started_calls.empty()
    assert stream.done()
    assert not app.events.listeners["message"]


@pytest.mark.parametrize("explicit", [False, True])
async def test_no_startup_action_when_false_or_omitted(explicit):
    options = {"on_start": False} if explicit else {}
    async with make_app(interval_seconds=3600, **options) as app:
        await asyncio.sleep(0)
        timer = app.schedules.timers["poll"]
        assert timer.next_run is not None
        assert timer.last_run is None
        assert app.started_calls.empty()


async def test_disabled_startup_job_leaves_the_normal_schedule_intact():
    async with Demo(
        scheduler=True,
        jobs={"disabled": job(enabled=False), "check": job()},
        schedules={"poll": {"job": "check", "on_start": "disabled", "wake_on": "change"}},
    ) as app:
        app.events.publish("change")
        record, _ = await app.next_call()
        assert record["job"] == "check"
        assert record["phase"] == "scheduled"
        assert app.job_manager.history.stats("disabled")["total"] == 0


async def test_local_run_invokes_only_the_requested_job(tmp_path, monkeypatch):
    import yaml
    from reme_app.services.cli import cli

    monkeypatch.chdir(tmp_path)
    config = {
        "jobs": {"check": job(), "init": job()},
        "schedules": {"timer": {"job": "check", "on_start": "init", "interval_seconds": 60}},
    }
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(config))
    calls = []

    async def capture(self, ctx):
        calls.append(ctx.execution["job"])
        return ctx.request.value

    monkeypatch.setattr(Record, "execute", capture)
    result = await cli(Demo, ["run", "config=app.yaml", "check", "value=manual", "--json"])
    assert result["answer"] == "manual"
    assert calls == ["check"]


async def test_timer_stops_even_when_cancelled_before_its_first_turn():
    app = make_app(wake_on="message")
    await app.start()
    assert len(app.events.listeners["message"]) == 1
    await app.close()
    assert not app.events.listeners["message"]


async def test_repeated_cancel_does_not_stop_schedule():
    async with make_app(wake_on="wake", params={"value": "hold"}) as app:
        app.events.publish("wake")
        run, _ = await app.next_call()
        params = dict(action="cancel", name="check", execution_id=run["execution_id"], expected_worker_id=app.worker_id)
        await asyncio.gather(app.call("manage_jobs", **params), app.call("manage_jobs", **params))
        await asyncio.wait_for(app.cleaned.wait(), 2)
        app.events.publish("wake")
        next_run, _ = await app.next_call()
        assert next_run["execution_id"] != run["execution_id"]
        app.release.set()


async def test_shutdown_when_step_handles_cancel():
    app = make_app(wake_on="wake", params={"value": "catch"})
    await app.start()
    app.events.publish("wake")
    await app.next_call()
    await asyncio.wait_for(app.close(), 2)
    assert app.cleaned.is_set()
    assert not app.job_manager.handles


async def test_shutdown_during_restart_does_not_leave_a_timer_running():
    app = make_app(wake_on="wake", params={"value": "catch"})
    await app.start()
    app.events.publish("wake")
    await app.next_call()
    restart = asyncio.create_task(
        app.call("manage_jobs", action="restart", name="check", expected_worker_id=app.worker_id)
    )
    async with asyncio.timeout(2):
        await app.cleaned.wait()
        await app.close()
    assert not any(task.get_name() == "poll" for task in asyncio.all_tasks())
    assert (await restart).metadata["error"]["code"] == "not_started"
    async with app:
        app.release.set()
        app.events.publish("wake")
        await app.next_call()
    assert app.started_calls.empty()
