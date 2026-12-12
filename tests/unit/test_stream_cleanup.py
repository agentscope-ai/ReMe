"""Repeated cancellation must not interrupt owned stream cleanup."""

import asyncio

import pytest

from reme.components.job.stream import execute_stream_task


@pytest.mark.asyncio
async def test_repeated_cancellation_joins_the_producers_cleanup():
    """A second disconnect cannot tear down a producer midway through its finally block."""
    started, cleaning, release, closed = (asyncio.Event() for _ in range(4))

    async def produce():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            closed.set()

    producer = asyncio.create_task(produce())
    chunks = execute_stream_task(asyncio.Queue(), producer)
    receiver = asyncio.create_task(anext(chunks))
    try:
        await started.wait()
        receiver.cancel()
        await asyncio.wait_for(cleaning.wait(), 1)
        receiver.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await receiver
        assert closed.is_set()
    finally:
        release.set()
        await asyncio.gather(receiver, producer, return_exceptions=True)
        await chunks.aclose()


@pytest.mark.asyncio
async def test_cancellation_during_the_final_queue_wait_is_not_swallowed():
    """Completing the producer cannot turn a concurrent cancellation into DONE."""
    cleaning, release = asyncio.Event(), asyncio.Event()

    class Queue(asyncio.Queue):
        """Expose the cancellation boundary of the final empty-queue waiter."""

        async def get(self):
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()

    producer = asyncio.create_task(asyncio.sleep(0))
    await producer
    chunks = execute_stream_task(Queue(), producer)
    receiver = asyncio.create_task(anext(chunks))
    try:
        await asyncio.wait_for(cleaning.wait(), 1)
        receiver.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await receiver
    finally:
        release.set()
        await asyncio.gather(receiver, return_exceptions=True)
        await chunks.aclose()
