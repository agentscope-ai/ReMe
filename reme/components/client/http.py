"""HTTP client for ReMe services."""

import json
import os
import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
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
from .base import BaseClient, api_token_headers, display_chunks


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
            host, port = self._resolve_service_address(host, port)
            base_url = self._build_service_url(host, port)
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
    async def job_response(self, action: str, payload: dict):
        """Open one Job response, preserving the distinction between JSON and SSE."""
        if self.client is None:
            raise RuntimeError("Client not initialized. Call _start() first.")

        async with self.client.stream("POST", f"/{action}", json=payload) as resp:
            resp.raise_for_status()
            yield resp

    async def _iter_stream_chunks(self, action: str, payload: dict) -> AsyncGenerator[StreamChunk, None]:
        """Send request and yield raw StreamChunks; auto-detects JSON vs SSE via Content-Type.

        For JSON responses: yields a single CONTENT chunk with the raw response body.
        For SSE responses: yields each streaming chunk as it arrives.
        """
        async with self.job_response(action, payload) as resp:
            ctype = resp.headers.get("content-type", "")

            if ctype.startswith(SSE_MEDIA_TYPE):
                async for chunk in event_chunks(resp.aiter_lines()):
                    yield chunk
                return
            body = await resp.aread()
            yield StreamChunk(chunk_type=ChunkEnum.CONTENT, chunk=body.decode())

    async def stream_chunks(self, action: str, /, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Yield the complete event stream, including errors and DONE, without display formatting."""
        async for chunk in self._iter_stream_chunks(action, kwargs):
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

    def _format_for_display(self, text: str) -> str:
        """Render a JSON response as human-friendly CLI text; pass through unrecognized payloads."""
        try:
            data = json.loads(text)
        except ValueError:
            return text
        if not (isinstance(data, dict) and isinstance(data.get("answer"), str)):
            return json.dumps(data, indent=2, ensure_ascii=False) if isinstance(data, (dict, list)) else text
        d = dict(data)
        answer = d.pop("answer")
        success = d.pop("success", None)
        metadata = d.pop("metadata", None)
        parts = [answer]
        status_pieces = []
        if success is not None:
            status_pieces.append("✅" if success else "❌")
        if self.show_metadata and metadata:
            status_pieces.append(json.dumps(metadata, ensure_ascii=False))
        if status_pieces:
            parts.append(" ".join(status_pieces))
        if d:
            parts.append(json.dumps(d, indent=2, ensure_ascii=False))
        return "\n".join(parts)

    # pylint: disable=invalid-overridden-method
    async def _execute(self, action: str, payload: dict) -> AsyncGenerator[str, None]:
        """Yield text chunks for CLI display; JSON responses are pretty-formatted."""
        async for text in display_chunks(self._iter_stream_chunks(action, payload)):
            yield self._format_for_display(text)

    async def _close(self) -> None:
        """Close the HTTP client."""
        if self.client is not None:
            await self.client.aclose()
            self.client = None
