"""Long-running background job with optional supervisor."""

import asyncio
import contextlib
import math
import random
import threading
import time
from contextvars import ContextVar

from .base_job import BaseJob
from ...core.registry import R
from ...core.context import RuntimeContext
from ...schema import Response

_supervised_job: ContextVar["BackgroundJob | None"] = ContextVar(
    "reme_supervised_job",
    default=None,
)


@R.register("background")
class BackgroundJob(BaseJob):
    """Long-running job started by Application._start; runs __call__ until close.

    Subclasses override __call__ (or use the default step-based body). If
    supervisor=True (default) and __call__ raises, it is restarted with
    exponential backoff (backoff_base * 2**attempt, capped at backoff_cap)
    plus ±50% jitter. __call__ must NOT swallow exceptions, otherwise the
    supervisor cannot trigger a restart.

    On close, the stop_event is set and the task is given up to
    ``close_timeout`` seconds to exit gracefully; after that it is cancelled.
    If a single run survives at least ``attempt_reset_after`` seconds before
    crashing, the backoff attempt counter resets — so a long-stable job that
    eventually crashes restarts quickly rather than at the capped delay.
    """

    _track_execution_default = True

    def __init__(
        self,
        supervisor: bool = True,
        backoff_base: float = 1.0,
        backoff_cap: float = 60.0,
        close_timeout: float = 5.0,
        attempt_reset_after: float = 60.0,
        use_thread_pool: bool = False,
        restart_on_toggle: bool = False,
        **kwargs,
    ):
        # Background jobs are long-running loops, not request-shaped callables —
        # forced off so they never get registered as service tools.
        kwargs.pop("enable_serve", None)
        super().__init__(enable_serve=False, **kwargs)
        self.supervisor: bool = supervisor
        self.backoff_base: float = backoff_base
        self.backoff_cap: float = backoff_cap
        self.close_timeout: float = close_timeout
        self.attempt_reset_after: float = attempt_reset_after
        self.use_thread_pool: bool = use_thread_pool
        self.restart_on_toggle = restart_on_toggle
        self._stop_event: asyncio.Event | threading.Event | None = None
        self._task: asyncio.Task | None = None

    async def _start(self) -> None:
        await super()._start()
        self._start_worker()

    def _start_worker(self):
        if self.use_thread_pool and self.app_context.thread_pool:
            self._stop_event = threading.Event()
            self._task = asyncio.get_event_loop().run_in_executor(
                self.app_context.thread_pool,
                lambda: asyncio.run(self._run_with_supervisor()),
            )
        else:
            self._stop_event = asyncio.Event()
            self._task = asyncio.create_task(self._run_with_supervisor())

    async def restart_worker(self):
        """Re-read runtime controls without reopening a Job during application shutdown."""
        async with self._lock:
            if self.is_started:
                self._stop_event.set()
                await self._shutdown_task()
                self._start_worker()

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
        except asyncio.TimeoutError:
            self._task.cancel()
            with contextlib.suppress(BaseException):
                await self._task
        except Exception:
            self.logger.exception(f"Background task '{self.name}' raised during close")
        self._task = None

    def _backoff_delay(self, attempt: int) -> float:
        """Exponential backoff with ±50% jitter, capped at backoff_cap."""
        try:
            capped = min(math.ldexp(self.backoff_base, attempt), self.backoff_cap)
        except OverflowError:
            capped = self.backoff_cap
        return min(capped * (0.5 + random.random()), self.backoff_cap)

    async def _wait_or_stop(self, delay: float) -> None:
        """Sleep up to delay, returning immediately when stop_event is set."""
        assert self._stop_event is not None
        if isinstance(self._stop_event, threading.Event):
            self._stop_event.wait(timeout=delay)
        else:
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

    async def _run_with_supervisor(self) -> None:
        assert self._stop_event is not None
        attempt = 0
        while not self._stop_event.is_set():
            started_at = time.monotonic()
            try:
                await self._run_once()
                return
            except Exception as e:
                if not self.supervisor:
                    raise
                # A long-stable run that just crashed restarts fresh rather than at the capped delay.
                if time.monotonic() - started_at >= self.attempt_reset_after:
                    attempt = 0
                delay = self._backoff_delay(attempt)
                self.logger.exception(f"job body crashed, restart in {delay:.2f}s error={e}")
                attempt += 1
                await self._wait_or_stop(delay)

    async def _run_once(self) -> None:
        """Track the actual body, including custom __call__ implementations and restarts."""
        context = RuntimeContext(stop_event=self._stop_event, **self.kwargs)
        token = _supervised_job.set(self)
        try:
            with self._execution(context):
                response = await self()
                if isinstance(response, Response):
                    context.response = response
        finally:
            _supervised_job.reset(token)

    async def __call__(self, **kwargs) -> Response:
        """Default body: run steps in order; errors propagate to supervisor."""
        merged = {**self.kwargs, **kwargs}
        context = RuntimeContext(stop_event=self._stop_event, **merged)
        if _supervised_job.get() is self:
            # Consume once so a nested call of this same job gets its own record.
            _supervised_job.set(None)
            return await self._run_steps(context)
        with self._execution(context):
            return await self._run_steps(context)
