"""Base client abstraction."""

import json
import os
from abc import abstractmethod
from collections.abc import AsyncGenerator

import httpx
from pydantic import BaseModel, Field, ValidationError

from ...constants import (
    REME_API_TOKEN,
    REME_API_TOKEN_HEADER,
    REME_DEFAULT_HOST,
    REME_DEFAULT_PORT,
    REME_SERVICE_INFO,
    normalize_connect_host,
)
from ...core.component import BaseComponent
from ...enumeration import ChunkEnum, ComponentEnum
from ...schema.agent_reply import reply_outcome


class _ServiceInfo(BaseModel, strict=True, extra="forbid", hide_input_in_errors=True):
    """Network address published by a running ReMe service."""

    host: str = Field(pattern=r"^\S+$")
    port: int = Field(ge=1, le=65535)


class BaseClient(BaseComponent):
    """Abstract base for clients that communicate with ReMe services."""

    component_type = ComponentEnum.CLIENT

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.client = None

    @staticmethod
    def _resolve_service_address(host: str | None, port: int | None) -> tuple[str, int]:
        """Use the published address for missing fields and defaults only when unpublished."""
        default_host, default_port = REME_DEFAULT_HOST, REME_DEFAULT_PORT
        if (host is None or port is None) and (raw := os.getenv(REME_SERVICE_INFO)):
            try:
                info = _ServiceInfo.model_validate_json(raw)
            except ValidationError:
                raise ValueError(f"Invalid {REME_SERVICE_INFO}") from None
            default_host, default_port = info.host, info.port
        address = _ServiceInfo(
            host=default_host if host is None else host,
            port=default_port if port is None else port,
        )
        return normalize_connect_host(address.host), address.port

    @staticmethod
    def _build_service_url(host: str, port: int, path: str = "") -> str:
        """Build a valid HTTP URL for the resolved service address, including IPv6 literals."""
        return str(httpx.URL(scheme="http", host=host, port=port, path=path))

    async def _start(self) -> None:
        """Initialize the client."""

    async def _close(self) -> None:
        """Close the client and release resources."""

    @abstractmethod
    def _execute(self, action: str, payload: dict) -> AsyncGenerator[str, None]:
        """Backend-specific execution; yield text chunks (single yield for non-streaming backends)."""

    @abstractmethod
    async def list_actions(self) -> list[dict]:
        """Discover available actions on the server; each dict is the raw backend descriptor."""

    async def __call__(self, action: str, /, **kwargs) -> AsyncGenerator[str, None]:
        """Pass the Job name positionally so every keyword belongs to the Job."""
        async for chunk in self.call_job(action, kwargs):
            yield chunk

    async def call_job(self, job_name: str, payload: dict) -> AsyncGenerator[str, None]:
        """Pass job arguments as a mapping so names such as ``action`` remain usable."""
        if job_name == "list":
            actions = await self.list_actions()
            yield json.dumps(actions, indent=2, ensure_ascii=False)
            return
        async for chunk in self._execute(job_name, payload):
            yield chunk


def api_token_headers() -> dict[str, str]:
    """Request headers for a client of the configured ReMe instance."""
    token = os.getenv(REME_API_TOKEN, "").strip()
    return {REME_API_TOKEN_HEADER: token} if token else {}


def display_chunk(chunk, text_blocks: dict[str, str]) -> str | None:
    """Render one event using the snapshots already displayed for this response."""
    if chunk.chunk_type == ChunkEnum.ERROR and chunk.metadata.get("will_retry") is not True:
        raise RuntimeError(str(chunk.chunk))
    if chunk.chunk_type in {ChunkEnum.DONE, ChunkEnum.REPLY_START}:
        return None
    if chunk.chunk_type == ChunkEnum.REPLY_END:
        outcome = reply_outcome(chunk)
        if outcome["status"] != "completed":
            raise RuntimeError(outcome["error"] or f"Agent reply ended: {outcome['status']}")
        return None
    chunk_payload = chunk.chunk
    if chunk_payload is None or chunk.metadata.get("visibility") == "diagnostic":
        return None
    if chunk.chunk_type == ChunkEnum.CONTENT and isinstance(chunk_payload, str) and chunk.block_id:
        previous = text_blocks.get(chunk.block_id, "")
        text_blocks[chunk.block_id] = previous + chunk_payload if chunk.event == "delta" else chunk_payload
        if chunk.event != "delta":
            chunk_payload = (
                chunk_payload[len(previous) :] if chunk_payload.startswith(previous) else "\n" + chunk_payload
            )
        if not chunk_payload:
            return None
    text = chunk_payload if isinstance(chunk_payload, str) else json.dumps(chunk_payload, ensure_ascii=False)
    return text


async def display_chunks(chunks):
    """Render deltas once and surface terminal failures to both CLI entry points."""
    text_blocks: dict[str, str] = {}
    async for chunk in chunks:
        text = display_chunk(chunk, text_blocks)
        if text is not None:
            yield text
