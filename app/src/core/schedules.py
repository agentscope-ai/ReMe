"""Application schedules and their lifecycle."""

import asyncio
from collections import defaultdict
from contextvars import Context
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from ..schema import FlowError
from ..schema.config import next_cron
from .access import Caller

__all__ = ["Schedules"]


class Schedules:
    def __init__(self, app):
        self.app = app
        self.paused = set()
        self.locks = defaultdict(asyncio.Lock)
        self.timers = {n: Timer(self, n, c) for n, c in app.config.schedules.items()}

    def refresh(self):
        for timer in self.timers.values():
            timer.refresh()

    async def close(self):
        loops = [timer.stop() for timer in self.timers.values() if timer.loop]
        await asyncio.gather(*loops, return_exceptions=True)
        for timer in self.timers.values():
            timer.loop = None
            timer.refresh()

    def for_job(self, job):
        return [t for t in self.timers.values() if t.config.job == job]

    async def restore(self):
        if self.app.daemon:
            data = await self.app.daemon.schedules()
            self.paused = set(data["paused"])
            self.app.drained = data["drained"]

    def start(self):
        for timer in self.timers.values():
            timer.start()

    async def set_paused(self, job, paused):
        async with self.locks[job]:
            for timer in self.for_job(job):
                name = timer.full_name
                if self.app.daemon:
                    await self.app.daemon.set_schedule_paused(name, paused=paused)
                if paused:
                    self.paused.add(name)
                else:
                    self.paused.discard(name)
                timer.refresh()

    async def restart(self, job):
        timers = [(t, t.loop) for t in self.for_job(job) if t.enabled]
        async with self.locks[job]:
            if not self.app.started:
                raise FlowError("not_started")
            # A concurrent restart already replaced the loops we were asked to stop.
            if any(timer.loop is not loop for timer, loop in timers):
                return
            running = [timer.stop() for timer, loop in timers if loop and not loop.done()]
            if running and (await asyncio.wait(running, timeout=10))[1]:
                raise FlowError("stop_timeout")
            # Application shutdown can begin while the old loops are exiting.
            if not self.app.started:
                raise FlowError("not_started")
            for timer, _ in timers:
                timer.start()

    def blocked(self, name):
        return self.app.drained or name in self.paused


class Timer:
    """Run one Job at a time and coalesce pending wake-ups for this schedule."""

    def __init__(self, owner, name, config):
        self.owner, self.name, self.config = owner, name, config
        self.app = owner.app
        self.full_name = self.app.registry.full_name("schedules", name)
        self.zone = ZoneInfo(config.timezone)
        self.interval = (
            max(timedelta.resolution, timedelta(seconds=config.interval_seconds))
            if config.interval_seconds is not None
            else None
        )
        self.caller = Caller("scheduler:" + self.full_name, protocol="scheduler")
        self.loop = self.next_run = self.error = None
        self.stopping = False
        self.completed = False
        self.skipped = 0
        self.last_run = None
        self.changed = asyncio.Event()
        self.wake_at = None
        self.unsubscribe = None

    @property
    def enabled(self):
        return self.config.enabled and self.app.config.jobs[self.config.job].enabled

    def describe(self):
        state = "active"
        if not self.enabled:
            state = "disabled"
        elif self.error:
            state = "failed"
        elif self.completed:
            state = "completed"
        elif self.owner.blocked(self.full_name):
            state = "paused"
        elif not self.loop or self.loop.done():
            state = "stopped"
        return {
            "name": self.name,
            "full_name": self.full_name,
            "job": self.config.job,
            "last_run": deepcopy(self.last_run),
            "state": state,
            "cron": self.config.cron,
            "interval_seconds": self.config.interval_seconds,
            "timezone": self.config.timezone,
            "error": self.error,
            "skipped": self.skipped,
            "next_run_at": self.next_run and self.next_run.isoformat(),
        }

    def start(self):
        if not self.enabled or (self.loop and not self.loop.done()):
            return
        self.error = self.next_run = self.wake_at = None
        self.changed = asyncio.Event()
        self.stopping = False
        self.completed = False
        self.loop = asyncio.create_task(self.supervise(), name=self.name, context=Context())
        # Subscribe before start returns, even if the caller publishes immediately.
        self.refresh()
        self.loop.add_done_callback(self._finished)

    def stop(self) -> asyncio.Task[None]:
        """End the timer even when a step handles its own cancellation."""
        assert self.loop is not None
        self.stopping = True
        self.refresh()
        self.loop.cancel()
        return self.loop

    def _finished(self, task):
        if task is self.loop:
            self.refresh()

    def refresh(self):
        """Drop pending triggers on pause or stop. Resuming starts a fresh clock."""
        if self.stopping or not self.loop or self.loop.done() or self.owner.blocked(self.full_name):
            self.next_run = self.wake_at = None
            if self.unsubscribe:
                self.unsubscribe()
                self.unsubscribe = None
        elif self.config.wake_on and self.unsubscribe is None:
            self.unsubscribe = self.app.events.subscribe(self.config.wake_on, self.notify)
        self.changed.set()

    async def notify(self, _event):
        if self.unsubscribe and self.wake_at is None:
            self.wake_at = asyncio.get_running_loop().time() + self.config.coalesce_seconds
            self.changed.set()

    async def invoke(self, name, phase, params, due=None):
        manager = self.app.job_manager
        job = manager.get_visible(name, self.caller)
        if not job:
            raise FlowError("forbidden")
        if self.owner.blocked(self.full_name):
            return
        # A management cancellation targets this execution, never the timer loop.
        result = await asyncio.create_task(
            manager.execute(job, params, self.caller, phase, due=due, schedule_name=self.full_name)
        )
        self.last_run = {
            "at": datetime.now(UTC).isoformat(),
            "phase": phase,
            "success": result.success,
            "error": result.metadata.get("error", {}).get("code"),
            "task_ids": result.metadata.get("task_ids", []),
        }
        if not result.success:
            self.app.logger.error("schedule=%s job=%s error=%s", self.name, name, self.last_run["error"])

    def following(self, current):
        if self.config.cron:
            return next_cron(self.config.cron, current.astimezone(self.zone))
        if self.interval:
            return current + self.interval
        return None

    def advance(self, end, due):
        """Skip expired slots without moving the original cadence for an early wake-up."""
        if self.next_run is None or self.next_run > end:
            return
        if self.interval:
            elapsed = 1 + (end - self.next_run) // self.interval
            self.skipped += elapsed - int(due)
            self.next_run += elapsed * self.interval
        else:
            self.next_run = self.following(end)

    async def supervise(self):
        cfg = self.config
        loop = asyncio.get_running_loop()
        try:
            if cfg.on_start and not self.owner.blocked(self.full_name):
                name = cfg.job if cfg.on_start is True else cfg.on_start
                if self.app.config.jobs[name].enabled:
                    await self.invoke(name, "init", cfg.params if cfg.on_start is True else {})
            while not self.stopping:
                self.changed.clear()
                if self.owner.blocked(self.full_name):
                    await self.changed.wait()
                    continue
                now = datetime.now(UTC)
                if self.next_run is None:
                    self.next_run = self.following(now)
                    if self.next_run is None and not cfg.wake_on:
                        self.completed = True
                        return
                delay = (self.next_run - now).total_seconds() if self.next_run else None
                if self.wake_at is not None:
                    remaining = self.wake_at - loop.time()
                    delay = remaining if delay is None else min(delay, remaining)
                if delay is None:
                    await self.changed.wait()
                    continue
                if delay > 0:
                    try:
                        async with asyncio.timeout(delay):
                            await self.changed.wait()
                    except TimeoutError:
                        pass
                    continue

                # A due tick also consumes a pending notification. A new one during
                # the call sets wake_at again and will be handled on the next pass.
                due = self.next_run if self.next_run is not None and self.next_run <= now else None
                self.wake_at = None
                await self.invoke(cfg.job, "scheduled", cfg.params, (due or now).isoformat())
                self.advance(datetime.now(UTC), due is not None)
        except Exception as exc:
            self.error = type(exc).__name__
            self.app.logger.error("schedule=%s error=%s", self.name, self.error)
