"""Streaming job for real-time output delivery."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from typing import Any

from ..core.job_scope import service_tool_scope
from ..core.registry import R
from ..enumeration import ChunkEnum
from ..schema.stream_chunk import StreamChunk
from ..utils.concurrency import finish_cleanup
from ..utils.logging import get_logger
from .base import BaseJob, _describe_exception


@R.register("stream")
class StreamJob(BaseJob):
    """Job that streams chunks to a queue instead of returning a Response."""

    def __init__(self, *args, stream_queue_size: int = 0, **kwargs):
        kwargs.setdefault("exposure", "http")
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
        async with self._execution(**kwargs) as context:
            try:
                await self._run_steps(context)
                # Progress does not imply success. Keep an explicit terminal error authoritative.
                answer = context.response.answer
                if not context.response.success and context.stream_error is None:
                    error = answer if answer not in ("", None) else f"Job '{self.name}' failed"
                    await context.add_stream_chunk(StreamChunk(chunk_type=ChunkEnum.ERROR, chunk=error))
                elif not context.stream_started and answer not in ("", None):
                    await context.add_stream_chunk(StreamChunk(chunk=answer))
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
    consumer = None
    finished = False
    try:
        while True:
            if not finished:
                consumer = asyncio.create_task(stream_queue.get())
                await asyncio.wait({consumer, task}, return_when=asyncio.FIRST_COMPLETED)
                finished = task.done()
                if not consumer.done():
                    # Join the empty-queue waiter before reporting completion.
                    consumer.cancel()
                    await finish_cleanup(asyncio.gather(consumer, return_exceptions=True))
                    consumer = None
            if finished:
                if task.cancelled():
                    raise asyncio.CancelledError(f"Task cancelled: {task_name}" if task_name else "Task cancelled")
                if (exc := task.exception()) is not None:
                    message = f"Task error in {task_name}: {exc}" if task_name else f"Task error: {exc}"
                    logger.error(message, exc_info=exc)
                    raise exc

            if consumer is not None:
                chunk = consumer.result()
                consumer = None
            elif not stream_queue.empty():
                chunk = stream_queue.get_nowait()
            else:
                # The producer exited without an explicit sentinel.
                chunk = StreamChunk(chunk_type=ChunkEnum.DONE, done=True)

            if chunk.chunk_type == ChunkEnum.DONE and not chunk.done:
                chunk = chunk.model_copy(update={"done": True})
            yield chunk
            if chunk.done:
                return
    finally:
        owned = [task, *([consumer] if consumer is not None else [])]
        for pending in owned:
            if not pending.done():
                pending.cancel()
        await finish_cleanup(asyncio.gather(*owned, return_exceptions=True))
