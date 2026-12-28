import asyncio

from ..schema import FlowError, Response, StreamChunk


async def stream_response(job, params, caller, *, prepared=None):
    queue = asyncio.Queue(maxsize=32)
    task = asyncio.create_task(job.app.job_manager.execute(job, params, caller, queue=queue, prepared=prepared))

    def wake(_):
        if queue.empty():
            queue.put_nowait(None)

    task.add_done_callback(wake)
    try:
        while not task.done() or not queue.empty():
            chunk = await queue.get()
            if chunk is None:
                break
            yield chunk
        response = Response().fail(FlowError("cancelled")) if task.cancelled() else task.result()
        yield StreamChunk(event="done", data=response)
    finally:
        if not task.done() and not job.config.cancel_on_disconnect:

            async def drain():
                while not task.done():
                    await queue.get()
                await task

            job.app.job_manager.background(drain())
        else:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
