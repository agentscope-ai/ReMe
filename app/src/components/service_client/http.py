"""Send Job requests and consume the framework's JSON and SSE responses."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from ...core.registry import register
from ...schema import FlowError, JobChunk, Response
from .base import BaseServiceClient

if TYPE_CHECKING:
    import httpx


def _result(payload) -> Response:
    """Require an explicit Job outcome before applying the model's local defaults."""
    result = Response.model_validate(payload, strict=True)
    if "success" not in result.model_fields_set:
        raise ValueError("Missing Job status")
    if result.success:
        if "answer" not in result.model_fields_set:
            raise ValueError("Missing Job answer")
    else:
        error = result.metadata.get("error")
        if not isinstance(error, dict) or not isinstance(error.get("code"), str) or not error["code"]:
            raise ValueError("Missing Job error")
    return result


def _response(reply: httpx.Response) -> Response:
    try:
        result = _result(reply.json())
    except ValueError:
        if not reply.is_success:
            reply.raise_for_status()
        raise FlowError("invalid_response") from None
    # A gateway error cannot be a successful Job. Preserve typed failures from the server.
    if result.success and not reply.is_success:
        reply.raise_for_status()
    return result


async def request(client: httpx.AsyncClient, job: str, params: dict) -> Response:
    return _response(await client.post("/jobs/" + job, json=params, headers={"Accept": "application/json"}))


async def stream(client: httpx.AsyncClient, job: str, params: dict) -> AsyncGenerator[JobChunk, None]:
    """Release the HTTP response before yielding the terminal Job result."""
    async with client.stream("POST", "/jobs/" + job, json=params, headers={"Accept": "text/event-stream"}) as reply:
        media_type = reply.headers.get("content-type", "").partition(";")[0].strip().lower()
        if not reply.is_success or media_type != "text/event-stream":
            await reply.aread()
            result = _response(reply)
            if result.success:
                raise FlowError("incomplete_stream")
        else:
            async for line in reply.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    chunk = JobChunk.model_validate_json(line[5:], strict=True)
                    if not {"event", "data"} <= chunk.model_fields_set:
                        raise ValueError("Missing Job event or data")
                    if chunk.event == "done":
                        result = _result(chunk.data)
                        break
                except ValueError:
                    raise FlowError("invalid_response") from None
                yield chunk
            else:
                raise FlowError("incomplete_stream")
    yield JobChunk(event="done", data=result)


@register("http")
class HttpServiceClient(BaseServiceClient):
    async def _start(self):
        import httpx

        token = self.settings.token
        self.client = httpx.AsyncClient(
            base_url=self.settings.url,
            headers={"Authorization": "Bearer " + token} if token else {},
            timeout=60,
        )

    async def _close(self):
        if hasattr(self, "client"):
            await self.client.aclose()

    async def call(self, job: str, /, **params) -> Response:
        return await request(self.client, job, params)

    def stream(self, job: str, /, **params) -> AsyncGenerator[JobChunk, None]:
        return stream(self.client, job, params)

    async def list_actions(self) -> list[dict]:
        result = await self.call("help", name=None)
        if not result.success:
            error = result.metadata["error"]
            raise FlowError(error["code"], error.get("message", ""), retryable=error.get("retryable", False))
        if not isinstance(result.answer, list) or not all(isinstance(item, dict) for item in result.answer):
            raise FlowError("invalid_response")
        return result.answer
