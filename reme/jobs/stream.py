"""Streaming job for real-time output delivery."""

import asyncio
import sys
from collections.abc import AsyncGenerator, Awaitable
from contextlib import aclosing, asynccontextmanager

from ..core.job_scope import service_tool_scope
from ..core.registry import R
from ..enumeration import ChunkEnum
from ..schema.stream_chunk import StreamChunk
from ..utils.concurrency import finish_cleanup
from .base import BaseJob, _describe_exception


async def finish_stream_cleanup(operation: Awaitable) -> None:
    """Join cleanup without letting a second cancellation replace the original failure."""
    interrupted = sys.exception() is not None
    try:
        await finish_cleanup(operation)
    except asyncio.CancelledError:
        if not interrupted:
            raise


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
            async with aclosing(self._stream_chunks(queue, task)) as chunks:
                yield chunks
        finally:
            task.cancel()
            await finish_stream_cleanup(asyncio.gather(task, return_exceptions=True))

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

    async def _stream_chunks(
        self, queue: asyncio.Queue[StreamChunk], producer: asyncio.Task[None]
    ) -> AsyncGenerator[StreamChunk, None]:
        """Drain queued output, waiting for either more data or a producer failure."""
        while True:
            waiter = None
            if queue.empty() and not producer.done():
                waiter = asyncio.create_task(queue.get())
                try:
                    await asyncio.wait({waiter, producer}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not waiter.done():
                        waiter.cancel()
                        await finish_stream_cleanup(asyncio.gather(waiter, return_exceptions=True))
                        waiter = None

            if producer.done():
                if producer.cancelled():
                    raise asyncio.CancelledError(f"Task cancelled: {self.name}")
                if (exc := producer.exception()) is not None:
                    self.logger.error(f"Task error in {self.name}: {exc}", exc_info=exc)
                    raise exc

            if waiter is not None:
                chunk = waiter.result()
            elif not queue.empty():
                chunk = queue.get_nowait()
            else:
                raise RuntimeError(f"Stream {self.name} ended without DONE")

            yield chunk
            if chunk.chunk_type == ChunkEnum.DONE:
                return
