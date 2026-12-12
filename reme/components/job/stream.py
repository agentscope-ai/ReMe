"""Streaming job for real-time output delivery."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from typing import Any

from ...core.context import RuntimeContext
from ...core.job_scope import service_tool_scope
from ...core.registry import R
from ...enumeration import ChunkEnum
from ...schema.stream_chunk import StreamChunk
from ...utils.concurrency import finish_cleanup
from ...utils.logging import get_logger
from .base import BaseJob, _describe_exception


@R.register("stream")
class StreamJob(BaseJob):
    """Job that streams chunks to a queue instead of returning a Response."""

    def __init__(self, *args, stream_queue_size: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(stream_queue_size, bool) or not isinstance(stream_queue_size, int) or stream_queue_size < 0:
            raise ValueError("stream_queue_size must be a nonnegative integer")
        self.stream_queue_size = stream_queue_size

    @asynccontextmanager
    async def stream(self, _visible_jobs=None, **kwargs):
        """Own the bounded queue and join the producer even before the first read."""
        queue = asyncio.Queue(maxsize=self.stream_queue_size)

        with service_tool_scope(_visible_jobs):
            task = asyncio.create_task(self(stream_queue=queue, **kwargs), name=f"stream-{self.name}")
        try:
            async with aclosing(execute_stream_task(queue, task, self.name)) as chunks:
                yield chunks
        finally:
            if not task.done():
                task.cancel()
                await finish_cleanup(asyncio.gather(task, return_exceptions=True))

    async def __call__(self, **kwargs) -> None:
        """Run steps; emit failures as ERROR chunks, then a terminal DONE marker."""
        merged = {**self.kwargs, **kwargs}
        context = RuntimeContext(**merged)
        with self._execution(context):
            try:
                await self._run_steps(context)
                # A regular Step can also be the only Step in a streaming Job.
                if not context.stream_started and context.response.answer not in ("", None):
                    kind = ChunkEnum.CONTENT if context.response.success else ChunkEnum.ERROR
                    await context.add_stream_chunk(StreamChunk(chunk_type=kind, chunk=context.response.answer))
            except Exception as e:
                context.response.success = False
                context.response.answer = _describe_exception(e)
                self.logger.exception(f"Stream job '{self.name}' failed: {context.response.answer}")
                await context.add_stream_string(str(e), ChunkEnum.ERROR)
                context.stream_error = context.response.answer
            else:
                if context.stream_error is not None:
                    self.logger.error(f"Stream job '{self.name}' failed: {context.stream_error}")
            # Always emit DONE so consumers can detach even after an error.
            await context.add_stream_done()


async def execute_stream_task(
    stream_queue: asyncio.Queue[StreamChunk],
    task: asyncio.Task[Any],
    task_name: str | None = None,
) -> AsyncGenerator[StreamChunk, None]:
    """Yield queued chunks while monitoring the producer and cancel it on exit."""
    logger = get_logger()
    consumer: asyncio.Task[StreamChunk] | None = None
    try:
        while True:
            consumer = get_chunk = asyncio.create_task(stream_queue.get())
            done, _pending = await asyncio.wait({get_chunk, task}, return_when=asyncio.FIRST_COMPLETED)

            # Producer still running — relay the next chunk and continue.
            if task not in done:
                chunk = get_chunk.result()
                yield chunk
                if chunk.done:
                    return
                continue

            # Producer finished. Capture any pending chunk, then stop the consumer wait
            # so we can inspect task state safely.
            pending_chunk: StreamChunk | None = None
            if get_chunk in done:
                pending_chunk = get_chunk.result()
            else:
                get_chunk.cancel()
                await finish_cleanup(asyncio.gather(get_chunk, return_exceptions=True))

            # Surface task failure first — an exception trumps trailing data.
            if task.cancelled():
                msg = f"Task cancelled: {task_name}" if task_name else "Task cancelled"
                raise asyncio.CancelledError(msg)
            exc = task.exception()
            if exc is not None:
                log_msg = f"Task error in {task_name}: {exc}" if task_name else f"Task error: {exc}"
                logger.error(log_msg, exc_info=exc)
                raise exc

            # Producer ended cleanly — flush pending + drain queue so no chunk is lost,
            # then emit the terminal sentinel.
            if pending_chunk is not None:
                yield pending_chunk
                if pending_chunk.done:
                    return
            while not stream_queue.empty():
                chunk = stream_queue.get_nowait()
                yield chunk
                if chunk.done:
                    return

            yield StreamChunk(chunk_type=ChunkEnum.DONE, chunk="", done=True)
            return

    finally:
        owned = [task, *([consumer] if consumer is not None else [])]
        for pending in owned:
            if not pending.done():
                pending.cancel()
        await finish_cleanup(asyncio.gather(*owned, return_exceptions=True))
