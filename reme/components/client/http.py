"""HTTP client for ReMe services."""

import json
import os
import re
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from hashlib import sha256

import httpx

from ...constants import (
    OPENAPI_SCHEMA_PATH,
    REME_API_TOKEN_HEADER,
    REME_SSE_DONE_MARKER,
    REME_WORKSPACE_HEADER,
    SSE_MEDIA_TYPE,
)
from ...core.registry import R
from ...enumeration import ChunkEnum
from ...schema import StreamChunk
from ...utils.concurrency import finish_cleanup
from ...utils.execution import decode_job_response
from .base import BaseClient, display_chunks
from .connection import api_token_headers, resolve_service_address, service_url


def event_chunk(line: str) -> StreamChunk | None:
    """Decode one ReMe event, ignoring heartbeats and non-data fields."""
    if not line.startswith("data:"):
        return None
    data = line[len("data:") :]
    if data.strip() == REME_SSE_DONE_MARKER:
        return StreamChunk(chunk_type=ChunkEnum.DONE)
    chunk = StreamChunk.model_validate_json(data)
    if chunk.chunk_type == ChunkEnum.DONE:
        raise RuntimeError(f"Expected the SSE marker {REME_SSE_DONE_MARKER}")
    return chunk


async def event_chunks(lines):
    """Decode ReMe SSE without treating a broken stream as successful."""
    async for line in lines:
        chunk = event_chunk(line)
        if chunk is None:
            continue
        yield chunk
        if chunk.chunk_type == ChunkEnum.DONE:
            return
    raise RuntimeError("Stream ended without DONE")


@R.register("http")
class HttpClient(BaseClient):
    """HTTP client that auto-adapts to JSON or SSE endpoints via Content-Type."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        timeout: float = 3600.0,
        show_metadata: bool = False,
        send_api_token: bool = True,
        base_url: str | None = None,
        api_token_env: str | None = None,
        platform_token_env: str | None = None,
        expected_workspace: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.headers = api_token_headers() if base_url is None and send_api_token and not api_token_env else {}
        if base_url is None:
            host, port = resolve_service_address(host, port)
            base_url = service_url(host, port)
        url = httpx.URL(base_url)
        if url.scheme not in {"http", "https"} or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("Expected an HTTP service URL without credentials, query or fragment")
        self.base_url = str(url).rstrip("/")
        if expected_workspace is not None:
            self.headers[REME_WORKSPACE_HEADER] = sha256(expected_workspace.encode()).hexdigest()
        if send_api_token and api_token_env and (token := os.getenv(api_token_env)):
            self.headers[REME_API_TOKEN_HEADER] = token
        if platform_token_env and (token := os.getenv(platform_token_env)):
            if (
                url.scheme != "https"
                or url.port not in (None, 443)
                or not re.fullmatch(
                    r"(?:[a-z0-9-]+\.hf\.space|studio-[a-z0-9-]+\.api-inference\.modelscope\.net)",
                    url.host,
                )
            ):
                raise ValueError("Platform credentials require a recognized private Space API origin")
            self.headers["Authorization"] = f"Bearer {token}"
        self.timeout = timeout
        self.show_metadata = show_metadata

    async def _start(self) -> None:
        """Initialize the HTTP client."""
        if self.client is None:
            self.client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                headers=self.headers,
            )

    async def upload(self, local_path, remefs_path, *, overwrite=False):
        from .transfer import transfer

        return await transfer(
            "upload", client=self.client, local_path=local_path, remefs_path=remefs_path, overwrite=overwrite
        )

    async def download(self, remefs_path, local_path, *, overwrite=False):
        from .transfer import transfer

        return await transfer(
            "download", client=self.client, local_path=local_path, remefs_path=remefs_path, overwrite=overwrite
        )

    @asynccontextmanager
    async def job_response(
        self, action: str, payload: dict
    ) -> AsyncGenerator[dict | AsyncGenerator[StreamChunk, None], None]:
        """Open one Job response, preserving the distinction between JSON and SSE."""
        if self.client is None:
            raise RuntimeError("Client not initialized. Call _start() first.")

        async with self.client.stream("POST", f"/{action}", json=payload) as resp:
            resp.raise_for_status()
            media_type = resp.headers.get("content-type", "").partition(";")[0].strip().lower()
            if media_type == SSE_MEDIA_TYPE:
                async with aclosing(event_chunks(resp.aiter_lines())) as chunks:
                    yield chunks
            else:
                yield decode_job_response(await resp.aread())

    async def stream_chunks(self, action: str, /, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Yield a streaming Job's events, including errors and DONE."""
        async with self.job_response(action, kwargs) as response:
            if isinstance(response, dict):
                raise ValueError(f"Job {action!r} did not return an event stream")
            async for chunk in response:
                yield chunk

    async def list_actions(self) -> list[dict]:
        """Return raw OpenAPI operations; each dict gets an `action` key (path without leading '/')."""
        if self.client is None:
            raise RuntimeError("Client not initialized. Call _start() first.")
        resp = await self.client.get(OPENAPI_SCHEMA_PATH)
        resp.raise_for_status()
        spec = resp.json()
        actions: list[dict] = []
        for path, methods in spec.get("paths", {}).items():
            for method, op in methods.items():
                actions.append({"action": path.lstrip("/"), "method": method.upper(), **op})
        return actions

    async def _execute(self, action: str, payload: dict) -> AsyncGenerator[str, None]:
        """Render a Job answer or pass through streamed text without reinterpreting it."""
        async with self.job_response(action, payload) as response:
            if isinstance(response, dict):
                answer = response["answer"]
                text = answer if isinstance(answer, str) else json.dumps(answer, indent=2, ensure_ascii=False)
                if not response["success"]:
                    raise RuntimeError(text)
                if self.show_metadata and response["metadata"]:
                    text += "\n" + json.dumps(response["metadata"], ensure_ascii=False)
                yield text
            else:
                async for text in display_chunks(response):
                    yield text

    async def _close(self) -> None:
        """Close the HTTP client."""
        client, self.client = self.client, None
        if client is not None:
            await finish_cleanup(client.aclose())
