"""JSON and server-sent event endpoints for registered Jobs."""

import asyncio
from collections.abc import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request as HttpRequest
from fastapi.responses import StreamingResponse

from ...constants import REME_SSE_DONE_MARKER, SSE_MEDIA_TYPE
from ...core.job_scope import service_tool_scope, tool_arguments
from ...enumeration import ChunkEnum
from ...jobs import BaseJob, StreamJob
from ...jobs.stream import finish_stream_cleanup
from ...schema import Request, Response
from ...schema.launch import RestartRequest

_SSE_HEARTBEAT_INTERVAL = 15


class _SSEResponse(StreamingResponse):
    """Close the Job stream even when sending a yielded frame fails."""

    body_iterator: AsyncGenerator[bytes, None]

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await finish_stream_cleanup(self.body_iterator.aclose())


def http_arguments(arguments: dict, injected: dict) -> dict:
    """Reject client overrides before opening a stream or running a Job."""
    try:
        return tool_arguments(arguments, injected, owner="the service")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def register_json(api: FastAPI, job: BaseJob, registered_names: set[str], injected: dict) -> None:
    """Register a job as POST /{job.name} returning a JSON Response."""

    restart = job.name == "restart_service" and "launch.restart" in job.app_context.metadata
    request_type = RestartRequest if restart else Request

    async def endpoint(request: request_type, http: HttpRequest) -> Response:
        arguments = http_arguments(request.model_dump(exclude_unset=True), injected)
        if restart:
            expected = http.headers.get("if-match")
            if expected is not None and arguments.setdefault("expected_run_id", expected) != expected:
                raise HTTPException(409, "Conflicting worker IDs")
            arguments["_defer_restart"] = http.scope["reme.defer_restart"]
        with service_tool_scope(registered_names):
            result = await job(**arguments)
        if restart and not result.success:
            raise HTTPException(result.metadata.get("status_code", 500), result.answer)
        return result

    api.post(
        f"/{job.name}",
        response_model=Response,
        status_code=202 if restart else 200,
        openapi_extra=(
            {"parameters": [{"in": "header", "name": "If-Match", "schema": {"type": "string"}}]} if restart else None
        ),
        description=job.description,
    )(endpoint)


def register_stream(api: FastAPI, job: StreamJob, registered_names: set[str], injected: dict) -> None:
    """Register a StreamJob as POST /{job.name} streaming chunks as text/event-stream."""

    async def endpoint(request: Request) -> StreamingResponse:
        arguments = http_arguments(request.model_dump(exclude_unset=True), injected)

        async def body() -> AsyncGenerator[bytes, None]:
            async with job.stream(_visible_jobs=registered_names, **arguments) as chunks:
                yield b": keep-alive\n\n"
                while True:
                    pending = asyncio.create_task(anext(chunks))
                    try:
                        while not (await asyncio.wait({pending}, timeout=_SSE_HEARTBEAT_INTERVAL))[0]:
                            yield b": keep-alive\n\n"
                    except BaseException:
                        # A read can finish while the heartbeat is in flight.
                        pending.cancel()
                        await finish_stream_cleanup(asyncio.gather(pending, return_exceptions=True))
                        raise
                    try:
                        chunk = pending.result()
                    except StopAsyncIteration:
                        return
                    # Unicode line separators also split lines in HTTP clients such as httpx.
                    if chunk.chunk_type == ChunkEnum.DONE:
                        yield f"data:{REME_SSE_DONE_MARKER}\n\n".encode()
                        return
                    yield f"data:{chunk.model_dump_json(ensure_ascii=True)}\n\n".encode()

        return _SSEResponse(
            body(),
            media_type=SSE_MEDIA_TYPE,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    api.post(f"/{job.name}")(endpoint)
