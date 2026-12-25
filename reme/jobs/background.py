"""Long-running background job with optional supervisor."""

import asyncio
import contextlib
import random
import time
from abc import abstractmethod

from ..core.context import RuntimeContext
from ..core.registry import R
from ..schema import Response
from .base import BaseJob

_MAX_DELAY = 60.0
_RESET_AFTER = 60.0


class SupervisedJob(BaseJob):
    """Own the task, shutdown signal and retry policy of an automatic Job."""

    _track_execution_default = True

    def __init__(self, supervisor: bool = True, close_timeout: float = 5.0, **kwargs):
        super().__init__(**kwargs)
        self.supervisor = supervisor
        self.close_timeout = close_timeout
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task | None = None

    async def _start(self) -> None:
        await super()._start()
        self._stop_event = asyncio.Event()
        if self.app_context.schedule_cron:
            self._launch()

    def _launch(self) -> None:
        self._task = asyncio.create_task(self._run_with_supervisor(), name=f"background-{self.name}")

    async def _close(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        await self._shutdown_task()
        await super()._close()

    async def _shutdown_task(self) -> None:
        """Wait close_timeout for graceful exit, then force-cancel."""
        if self._task is None:
            return
        try:
            # shield prevents wait_for's cancellation from propagating to the task itself,
            # so a timeout here truly times out instead of cancelling silently.
            await asyncio.wait_for(asyncio.shield(self._task), timeout=self.close_timeout)
        except asyncio.CancelledError:
            # A FileSystem call may cancel its own worker in response to stop_event.
            # Cancellation of the caller closing this Job must still propagate.
            if not self._task.cancelled() or asyncio.current_task().cancelling():
                raise
        except asyncio.TimeoutError:
            self._task.cancel()
            with contextlib.suppress(BaseException):
                await self._task
        except Exception:
            self.logger.exception(f"Background task '{self.name}' raised during close")
        self._task = None

    async def _wait_or_stop(self, delay: float | None) -> None:
        assert self._stop_event is not None
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop_event.wait(), timeout=delay)

    async def _run_with_supervisor(self) -> None:
        assert self._stop_event is not None
        backoff = 1.0
        while not self._stop_event.is_set():
            started_at = time.monotonic()
            try:
                await self._run_background()
                return
            except Exception as e:
                if not self.supervisor:
                    raise
                if time.monotonic() - started_at >= _RESET_AFTER:
                    backoff = 1.0
                delay = min(backoff * random.uniform(0.5, 1.5), _MAX_DELAY)
                self.logger.exception(f"job body crashed, restart in {delay:.2f}s error={e}")
                backoff = min(backoff * 2, _MAX_DELAY)
                await self._wait_or_stop(delay)

    @abstractmethod
    async def _run_background(self) -> None:
        """Run the body supervised by this task."""


@R.register("background")
class BackgroundJob(SupervisedJob):
    """Run an internal async task and restart it on uncaught exceptions."""

    def __init__(self, **kwargs):
        kwargs["exposure"] = "internal"
        super().__init__(**kwargs)

    async def _run_background(self) -> None:
        await self()

    async def __call__(self, **kwargs) -> Response:
        async with self._execution(stop_event=self._stop_event, **kwargs) as context:
            context.response = await self._run(context)
            return context.response

    async def _run(self, context: RuntimeContext) -> Response:
        """Run one background body. Exceptions propagate to the supervisor."""
        return await self._run_steps(context)
