"""Base client abstraction."""

import json
from abc import abstractmethod
from collections.abc import AsyncGenerator

from ...core.component import BaseComponent
from ...enumeration import ChunkEnum, ComponentEnum
from ...schema.agent_reply import reply_outcome


class BaseClient(BaseComponent):
    """Abstract base for clients that communicate with ReMe services."""

    component_type = ComponentEnum.CLIENT

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.client = None

    @abstractmethod
    def _execute(self, action: str, payload: dict) -> AsyncGenerator[str, None]:
        """Backend-specific execution; yield text chunks (single yield for non-streaming backends)."""

    @abstractmethod
    async def list_actions(self) -> list[dict]:
        """Discover available actions on the server; each dict is the raw backend descriptor."""

    def __call__(self, action: str, /, **kwargs) -> AsyncGenerator[str, None]:
        """Pass the Job name positionally so every keyword belongs to the Job."""
        return self.call_job(action, kwargs)

    def call_job(self, job_name: str, payload: dict) -> AsyncGenerator[str, None]:
        """Return the backend stream directly so closing it releases the response."""
        return self._list_json() if job_name == "list" else self._execute(job_name, payload)

    async def _list_json(self) -> AsyncGenerator[str, None]:
        yield json.dumps(await self.list_actions(), indent=2, ensure_ascii=False)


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
