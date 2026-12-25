"""JSON and server-sent event endpoints for registered Jobs."""

import asyncio
import sys
from collections.abc import AsyncGenerator, Awaitable

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from ...constants import REME_SSE_DONE_MARKER, SSE_MEDIA_TYPE
from ...core.job_scope import service_tool_scope, tool_arguments
from ...enumeration import ChunkEnum
from ...jobs import BaseJob, StreamJob
from ...schema import Request, Response
from ...utils.concurrency import finish_cleanup

_SSE_HEARTBEAT_INTERVAL = 15


async def _finish_stream_cleanup(operation: Awaitable) -> None:
    """Join cleanup without letting a second cancellation replace the original failure."""
    interrupted = sys.exception() is not None
    try:
        await finish_cleanup(operation)
    except asyncio.CancelledError:
        if not interrupted:
            raise


class _SSEResponse(StreamingResponse):
    """Close the Job stream even when sending a yielded frame fails."""

    body_iterator: AsyncGenerator[bytes, None]

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await _finish_stream_cleanup(self.body_iterator.aclose())


def http_arguments(arguments: dict, injected: dict) -> dict:
    """Reject client overrides before opening a stream or running a Job."""
    try:
        return tool_arguments(arguments, injected, owner="the service")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def register_json(api: FastAPI, job: BaseJob, registered_names: set[str], injected: dict) -> None:
    """Register a job as POST /{job.name} returning a JSON Response."""

    async def endpoint(request: Request) -> Response:
        with service_tool_scope(registered_names):
            result = await job(**http_arguments(request.model_dump(exclude_unset=True), injected))
        return result

    api.post(
        f"/{job.name}",
        response_model=Response,
        description=job.description,
    )(endpoint)


def register_stream(api: FastAPI, job: StreamJob, registered_names: set[str], injected: dict) -> None:
    """Register a StreamJob as POST /{job.name} streaming chunks as text/event-stream."""

    async def endpoint(request: Request) -> StreamingResponse:
        arguments = http_arguments(request.model_dump(exclude_unset=True), injected)

        async def body() -> AsyncGenerator[bytes, None]:
            async with job.stream(_visible_jobs=registered_names, **arguments) as chunks:
                pending = None
                try:
                    yield b": keep-alive\n\n"
                    while True:
                        pending = asyncio.create_task(anext(chunks))
                        while not (await asyncio.wait({pending}, timeout=_SSE_HEARTBEAT_INTERVAL))[0]:
                            yield b": keep-alive\n\n"
                        try:
                            chunk = pending.result()
                        except StopAsyncIteration:
                            return
                        # Unicode line separators also split lines in HTTP clients such as httpx.
                        if chunk.chunk_type == ChunkEnum.DONE:
                            yield f"data:{REME_SSE_DONE_MARKER}\n\n".encode()
                            return
                        yield f"data:{chunk.model_dump_json(ensure_ascii=True)}\n\n".encode()
                finally:
                    if pending is not None and not pending.done():
                        pending.cancel()
                        await _finish_stream_cleanup(asyncio.gather(pending, return_exceptions=True))

        return _SSEResponse(
            body(),
            media_type=SSE_MEDIA_TYPE,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    api.post(f"/{job.name}")(endpoint)
