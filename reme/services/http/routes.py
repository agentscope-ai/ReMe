"""JSON and server-sent event endpoints for registered Jobs."""

import asyncio
from collections.abc import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from ...constants import REME_SSE_DONE_MARKER, SSE_MEDIA_TYPE
from ...core.job_scope import service_tool_scope, tool_arguments
from ...jobs import BaseJob, StreamJob
from ...schema import Request, Response
from ...utils.concurrency import finish_cleanup

_SSE_HEARTBEAT_INTERVAL = 15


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
        if job.name == "service_info":
            return JSONResponse(result.model_dump(mode="json"), headers={"Cache-Control": "no-store"})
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
                        payload = REME_SSE_DONE_MARKER if chunk.done else chunk.model_dump_json()
                        yield f"data:{payload}\n\n".encode()
                        if chunk.done:
                            return
                finally:
                    if pending is not None and not pending.done():
                        pending.cancel()
                        await finish_cleanup(asyncio.gather(pending, return_exceptions=True))

        return StreamingResponse(
            body(),
            media_type=SSE_MEDIA_TYPE,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    api.post(f"/{job.name}")(endpoint)
