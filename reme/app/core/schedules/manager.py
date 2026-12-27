import asyncio
from collections import defaultdict

from ...schema import FlowError
from .timer import Timer


class Schedules:
    def __init__(self, app):
        self.app = app
        self._drained = False
        self.paused = set()
        self.locks = defaultdict(asyncio.Lock)
        self.groups = defaultdict(asyncio.Lock)
        self.timers = {n: Timer(self, n, c) for n, c in app.config.schedules.items()}

    @property
    def drained(self):
        return self._drained

    @drained.setter
    def drained(self, value):
        if value != self._drained:
            self._drained = value
            for timer in self.timers.values():
                timer.refresh()

    def for_job(self, job):
        return [t for t in self.timers.values() if t.config.job == job]

    async def restore(self):
        if self.app.daemon:
            data = await self.app.daemon.internal("schedules")
            self.paused = set(data["paused"])
            self.drained = data["drained"]

    def start(self):
        for timer in self.timers.values():
            timer.start()

    async def set_paused(self, job, paused):
        async with self.locks[job]:
            for timer in self.for_job(job):
                name = timer.full_name
                if self.app.daemon:
                    await self.app.daemon.internal("schedule", name=name, paused=paused)
                if paused:
                    self.paused.add(name)
                else:
                    self.paused.discard(name)
                timer.refresh()

    async def restart(self, job):
        timers = [(t, t.loop) for t in self.for_job(job) if t.enabled]
        async with self.locks[job]:
            # A concurrent restart already replaced the loops we were asked to stop.
            if any(timer.loop is not loop for timer, loop in timers):
                return
            running = [loop for _, loop in timers if loop and not loop.done()]
            for loop in running:
                loop.cancel()
            if running and (await asyncio.wait(running, timeout=10))[1]:
                raise FlowError("stop_timeout")
            for timer, _ in timers:
                timer.start()

    def blocked(self, name):
        return self.drained or name in self.paused
