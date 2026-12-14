"""Long-running background job with optional supervisor."""

import asyncio
import contextlib
import math
import random
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar

from .base_job import BaseJob
from ...core.registry import R
from ...core.context import RuntimeContext
from ...schema import Response
from ...utils.async_utils import finish_cleanup

_supervised_job: ContextVar["BackgroundJob | None"] = ContextVar(
    "reme_supervised_job",
    default=None,
)


class _ThreadedWorker:
    """Keep a cancellable worker coroutine and its actual executor completion."""

    def __init__(self, pool: ThreadPoolExecutor, run: Callable[[], Awaitable[None]]) -> None:
        self._target: Future[tuple[asyncio.AbstractEventLoop, asyncio.Task[None]]] = Future()
        self.future = pool.submit(self._execute, run)

    def _execute(self, run: Callable[[], Awaitable[None]]) -> None:
        asyncio.run(self._run(run))

    async def _run(self, run: Callable[[], Awaitable[None]]) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._target.set_result((asyncio.get_running_loop(), task))
        await run()

    def cancel(self) -> None:
        """Cancel queued work, or signal the coroutine on its own loop."""
        if self.future.cancel() or self.future.done():
            return
        self._target.add_done_callback(self._cancel_target)

    @staticmethod
    def _cancel_target(target: Future[tuple[asyncio.AbstractEventLoop, asyncio.Task[None]]]) -> None:
        loop, task = target.result()
        try:
            loop.call_soon_threadsafe(task.cancel)
        except RuntimeError:
            if not loop.is_closed():
                raise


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
    During application shutdown, dependencies stay open until threaded workers exit.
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
        self._stop_event: asyncio.Event | threading.Event | None = None
        self._task: asyncio.Future[None] | None = None
        self._thread_worker: _ThreadedWorker | None = None
        self._draining_threads: set[asyncio.Future] = set()

    async def _start(self) -> None:
        await super()._start()
        if self.use_thread_pool and self.app_context.thread_pool:
            self._stop_event = threading.Event()
            self._thread_worker = _ThreadedWorker(self.app_context.thread_pool, self._run_with_supervisor)
            self._task = asyncio.wrap_future(self._thread_worker.future)
        else:
            self._stop_event = asyncio.Event()
            self._task = asyncio.create_task(self._run_with_supervisor())

    def request_stop(self) -> None:
        """Signal the worker without blocking shutdown of its peers."""
        if self._stop_event is not None:
            self._stop_event.set()

    async def _close(self) -> None:
        self.request_stop()
        if self._thread_worker is None:
            await self._shutdown_task()
        else:
            await finish_cleanup(self._shutdown_task())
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
            if self._thread_worker is None:
                self._task.cancel()
                with contextlib.suppress(BaseException):
                    await self._task
            else:
                # Cancelling the asyncio proxy cannot stop an executing thread.
                self._thread_worker.cancel()
                completion = asyncio.gather(self._task, return_exceptions=True)
                self._draining_threads.add(completion)
                completion.add_done_callback(self._draining_threads.discard)
        except Exception:
            self.logger.exception(f"Background task '{self.name}' raised during close")
        self._task = None
        self._thread_worker = None

    async def wait_for_thread_cleanup(self) -> None:
        """Keep application dependencies available until previously stopped workers exit."""
        if self._draining_threads:
            await asyncio.gather(*self._draining_threads)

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
