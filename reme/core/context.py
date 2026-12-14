"""Shared application state and per-invocation execution context."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from ..enumeration import ChunkEnum
from ..schema import ApplicationConfig, JobExecution, Response, StreamChunk
from .history import JobHistory
from .registry import ComponentRegistry, create_application_registry

if TYPE_CHECKING:
    from ..jobs import BaseJob
    from .component import BaseComponent


_current_job_execution: ContextVar[JobExecution | None] = ContextVar("reme_job_execution", default=None)
_job_lock_chain: ContextVar[tuple[object, ...]] = ContextVar("reme_job_lock_chain", default=())


class ApplicationContext:
    """Application-owned configuration, live resources and execution history."""

    def __init__(self, *, registry: ComponentRegistry | None = None, **kwargs):
        # Parse raw kwargs into a typed, validated config object.
        self.app_config: ApplicationConfig = ApplicationConfig(**kwargs)
        self.registry = registry or create_application_registry()

        # Populated by Application during initialization.
        self.components: dict[str, dict[str, "BaseComponent"]] = {}
        self.jobs: dict[str, "BaseJob"] = {}
        self.thread_pool: ThreadPoolExecutor | None = None
        self._component_guards: dict[tuple[str, str], asyncio.Lock] = {}
        self._job_locks: dict[str, asyncio.Lock] = {}
        self._job_owners: dict[str, object] = {}
        self.schedule_cron = True
        self.history = JobHistory(self.jobs, self.app_config)

        # Application-lifetime shared state. Values remain available across Job and Step
        # invocations while this Application is running, so Jobs may keep cross-call state here.
        # This is in-memory state, not durable storage; use workspace files or a store when state
        # must survive an Application restart.
        self.metadata: dict[str, Any] = {}

    def component_guard(self, kind: str, name: str) -> asyncio.Lock:
        """Coordinate background work with replacement across component generations."""
        return self._component_guards.setdefault((kind, name), asyncio.Lock())

    @asynccontextmanager
    async def job_guard(self, group: str):
        """Serialize whole invocations. A nested Job cannot wait for its own caller."""
        # Child tasks inherit context and can outlive the caller's lock acquisition.
        chain = _job_lock_chain.get()
        if self._job_owners.get(group) in chain:
            raise RuntimeError(f"Nested Job would deadlock on lock_group '{group}'")
        async with self._job_locks.setdefault(group, asyncio.Lock()):
            owner = self._job_owners[group] = object()
            token = _job_lock_chain.set((*chain, owner))
            try:
                yield
            finally:
                _job_lock_chain.reset(token)
                del self._job_owners[group]


class RuntimeContext:
    """Scratch space for a single execution.

    Holds the response object, an optional stream queue, a stop event, and a
    free-form data dict accessible via mapping-style operators (``ctx[key]``).
    """

    def __init__(
        self,
        response: Response | None = None,
        stream_queue: asyncio.Queue | None = None,
        stop_event: asyncio.Event | None = None,
        **kwargs,
    ):
        self.response: Response = response or Response()
        self.stream_queue: asyncio.Queue | None = stream_queue
        self.stop_event: asyncio.Event | None = stop_event
        self.data: dict = kwargs
        self.job_execution: JobExecution | None = _current_job_execution.get()
        self.step_error: Exception | None = None
        # Providers can emit terminal errors without raising or changing the Response.
        self.stream_started = False
        self.stream_error: str | None = None

    # ----- Data dict access ----------------------------------------------

    @property
    def arguments(self) -> dict:
        """Request fields only. Keep trusted execution metadata in data."""
        return {k: v for k, v in self.data.items() if not k.startswith("_") and k != "tool_context_id"}

    def get(self, key: str, default=None):
        """Get a value from the data dict with an optional default."""
        return self.data.get(key, default)

    def update(self, data: dict) -> "RuntimeContext":
        """Merge `data` into the context and return self for chaining."""
        self.data.update(data)
        return self

    def __getitem__(self, key: str):
        return self.data[key]

    def __setitem__(self, key: str, value):
        self.data[key] = value

    def __delitem__(self, key: str):
        del self.data[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data

    @classmethod
    def from_context(cls, context: "RuntimeContext | None" = None, **kwargs) -> "RuntimeContext":
        """Reuse `context` (merging kwargs into its data) or create a fresh one."""
        if context is None:
            return cls(**kwargs)
        return context.update(kwargs)

    # ----- Streaming -----------------------------------------------------

    @property
    def stream(self) -> bool:
        """Whether a stream queue is attached (i.e., streaming is enabled)."""
        return self.stream_queue is not None

    async def _enqueue(self, chunk: StreamChunk) -> None:
        """Put a chunk on the stream queue; raises when streaming is disabled."""
        if self.stream_queue is None:
            raise RuntimeError("Stream queue not initialized")
        if chunk.chunk_type == ChunkEnum.ERROR and chunk.metadata.get("will_retry") is not True:
            self.stream_error = str(chunk.chunk)
        if chunk.chunk_type == ChunkEnum.REPLY_END and chunk.status == "failed":
            self.stream_error = self.stream_error or str(
                chunk.metadata.get("error") or chunk.metadata.get("finished_reason") or "Agent reply failed",
            )
        await self.stream_queue.put(chunk)
        self.stream_started = True

    async def add_stream_string(self, chunk: str, chunk_type: ChunkEnum) -> "RuntimeContext":
        """Emit a text chunk to the stream queue."""
        await self._enqueue(StreamChunk(chunk_type=chunk_type, chunk=chunk))
        return self

    async def add_stream_chunk(self, chunk: StreamChunk) -> "RuntimeContext":
        """Emit a complete chunk while preserving session and tool metadata."""
        await self._enqueue(chunk)
        return self

    async def add_stream_done(self) -> "RuntimeContext":
        """Emit the terminal DONE marker to close the stream."""
        await self._enqueue(StreamChunk(chunk_type=ChunkEnum.DONE, chunk="", done=True))
        return self

    # ----- Misc ----------------------------------------------------------

    def apply_mapping(self, mapping: dict[str, str]) -> "RuntimeContext":
        """Copy ``data[source]`` to ``data[target]`` for each ``source: target`` pair."""
        if not mapping:
            return self
        for source, target in mapping.items():
            if source in self.data:
                self.data[target] = self.data[source]
        return self
