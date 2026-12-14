"""Cron-scheduled background job that runs its configured steps."""

import asyncio
import datetime
import math
from datetime import timedelta

from ..core.registry import R
from ..schema import ComponentConfig, Response
from ..utils.timezone import resolve_timezone
from .background import SupervisedJob


@R.register("cron")
class CronJob(SupervisedJob):
    """Run independent startup and scheduled phases, each callable on demand."""

    def __init__(
        self,
        cron: str,
        *,
        init_steps: list[ComponentConfig | dict] | None = None,
        enable_serve: bool = False,
        wake_on: str | None = None,
        coalesce_seconds: float = 0,
        **kwargs,
    ):
        super().__init__(enable_serve=enable_serve, **kwargs)
        self.init_steps = [ComponentConfig.model_validate(step) for step in init_steps or ()]
        self._running = asyncio.Lock()
        properties = self.parameters.get("properties", {})
        if "phase" in properties or "phase" in self.parameters.get("required", ()) or "phase" in self.kwargs:
            raise ValueError("phase is reserved for Cron invocation")
        phase = {
            "type": "string",
            "enum": ["init", "scheduled"] if self.init_steps else ["scheduled"],
            "default": "scheduled",
            "description": "Run just the startup steps (init) or the regular steps (scheduled).",
        }
        # Validate only business arguments. The dispatch parameter never reaches a Step.
        self.parameters = {**self.parameters, "type": "object", "properties": {**properties, "phase": phase}}
        if wake_on is not None and (not isinstance(wake_on, str) or not wake_on.strip()):
            raise ValueError("wake_on must be a nonempty event name")
        if not math.isfinite(coalesce_seconds) or coalesce_seconds < 0:
            raise ValueError("coalesce_seconds must be finite and nonnegative")
        self.wake_on = wake_on
        self.coalesce_seconds = coalesce_seconds
        self._wake = None
        self.cron_expr = cron

    @property
    def all_steps(self) -> list[ComponentConfig]:
        return self.steps + self.init_steps

    async def _start(self) -> None:
        from croniter import croniter

        if not croniter.is_valid(self.cron_expr):
            raise ValueError(f"Invalid cron expression: {self.cron_expr}")
        await super()._start()

    def _launch(self) -> None:
        if not self.app_context.schedule_cron:
            return
        if self.wake_on:
            self._wake = asyncio.Event()
            events = self.app_context.metadata.setdefault("cron.wake_events", {})
            events.setdefault(self.wake_on, set()).add(self._wake)
        super()._launch()

    async def _close(self):
        if self._wake is not None:
            self.app_context.metadata["cron.wake_events"][self.wake_on].discard(self._wake)
            self._wake.set()
        await super()._close()
        self._wake = None

    async def _wait_for_trigger(self):
        delay = self._next_fire_delay()
        if self._wake is None:
            await self._wait_or_stop(delay)
            return
        try:
            async with asyncio.timeout(delay):
                await self._wake.wait()
                # Bound the window from the first write, even during a continuous stream.
                if self.coalesce_seconds:
                    await self._wait_or_stop(self.coalesce_seconds)
        except TimeoutError:
            pass

    def _next_fire_delay(self) -> float:
        tz_name = self.app_context.app_config.timezone if self.app_context is not None else None
        now = datetime.datetime.now(resolve_timezone(tz_name))
        next_fire = next_cron_time(self.cron_expr, now)
        return max(0.0, next_fire.timestamp() - now.timestamp())

    async def __call__(self, phase: str = "scheduled", **kwargs) -> Response:
        """Run one phase without resetting the automatic schedule."""
        self.check_enabled()
        if phase not in ("init", "scheduled"):
            return Response(success=False, answer="phase must be 'init' or 'scheduled'")
        if phase == "init" and not self.init_steps:
            return Response(success=False, answer=f"Cron job '{self.name}' has no init_steps")
        if self._running.locked():
            return Response(success=False, answer=f"Cron job '{self.name}' is already running")
        return await self._run_phase(phase, **kwargs)

    async def _run_phase(self, phase: str, wake: asyncio.Event | None = None, /, **kwargs) -> Response:
        boundary = len(self.steps)
        selection = slice(boundary, None) if phase == "init" else slice(boundary)
        async with self._running, self._execution(stop_event=self._stop_event, **kwargs) as context:
            # Merge events received while queued. Writes during the run wake the next one.
            if wake is not None:
                wake.clear()
            return await self._respond(context, selection)

    async def _run_background(self) -> None:
        assert self._stop_event is not None
        if self.init_steps and not self._stop_event.is_set():
            result = await self._run_phase("init")
            if not result.success:
                raise RuntimeError(f"Cron job '{self.name}' startup failed: {result.answer}")
        while not self._stop_event.is_set():
            await self._wait_for_trigger()
            if self._stop_event.is_set():
                break
            result = await self._run_phase("scheduled", self._wake)
            if not result.success:
                self.logger.error(f"Cron job '{self.name}' failed: {result.answer}")


def next_cron_time(expression: str, now: datetime.datetime) -> datetime.datetime:
    """Find the earliest future trigger, including times repeated by a clock rollback."""
    from croniter import CroniterBadDateError, croniter

    try:
        next_fire = croniter(expression, now).get_next(datetime.datetime)
    except CroniterBadDateError:
        next_fire = None
    # The current wall time can repeat even if the next calendar match is
    # months away and has the same UTC offset as the first occurrence.
    offset_change = now.replace(fold=1).utcoffset() - now.utcoffset()
    if offset_change < timedelta():
        # A rollback can repeat an earlier wall time before croniter's first result.
        repeated = croniter(expression, now.replace(tzinfo=None) + offset_change)
        while True:
            try:
                candidate = repeated.get_next(datetime.datetime).replace(tzinfo=now.tzinfo, fold=1)
            except CroniterBadDateError:
                break
            if next_fire is not None and candidate.timestamp() >= next_fire.timestamp():
                break
            if candidate.timestamp() > now.timestamp():
                return candidate
    if next_fire is None:
        raise CroniterBadDateError("failed to find next date")
    return next_fire
