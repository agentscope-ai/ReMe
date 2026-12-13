"""Cron-scheduled background job that runs its configured steps."""

import datetime
from datetime import timedelta

from ..core.registry import R
from ..schema import Response
from ..utils.timezone import resolve_timezone
from .background import BackgroundJob


@R.register("cron")
class CronJob(BackgroundJob):
    """Run one Step sequence at startup when requested and on each cron trigger."""

    def __init__(self, cron: str, run_on_start: bool = False, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(run_on_start, bool):
            raise ValueError("run_on_start must be a boolean")
        self.cron_expr = cron
        self.run_on_start = run_on_start

    async def _start(self) -> None:
        from croniter import croniter

        if not croniter.is_valid(self.cron_expr):
            raise ValueError(f"Invalid cron expression: {self.cron_expr}")
        await super()._start()

    def _next_fire_delay(self) -> float:
        tz_name = self.app_context.app_config.timezone if self.app_context is not None else None
        now = datetime.datetime.now(resolve_timezone(tz_name))
        next_fire = next_cron_time(self.cron_expr, now)
        return max(0.0, next_fire.timestamp() - now.timestamp())

    async def __call__(self, **kwargs) -> Response:
        self.check_enabled()
        assert self._stop_event is not None
        if self.run_on_start and not self._stop_event.is_set():
            result = await self._execute_steps(**kwargs)
            if not result.success:
                raise RuntimeError(f"Cron job '{self.name}' startup failed: {result.answer}")
        while not self._stop_event.is_set():
            await self._wait_or_stop(self._next_fire_delay())
            if self._stop_event.is_set():
                break
            try:
                result = await self._execute_steps(**kwargs)
                if not result.success:
                    self.logger.error(f"Cron job '{self.name}' failed: {result.answer}")
            except Exception as exc:
                self.logger.exception(f"Cron job '{self.name}' failed: {exc}")
        return Response()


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
