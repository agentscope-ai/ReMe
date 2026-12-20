"""Exercise HTTP framing with the client's line decoder."""

import httpx
import pytest
from fastapi import FastAPI

from reme.components.agent.agent_wrapper.claude_code.events import raw_event_to_chunk
from reme.jobs import StreamJob
from reme.schema import StreamChunk
from reme.services.http.routes import register_stream


@pytest.mark.asyncio
async def test_unicode_separators_and_single_done():
    text = "中文\u0085next\u2028line\u2029paragraph"

    class Producer(StreamJob):
        async def __call__(self, stream_queue, **kwargs):
            await stream_queue.put(StreamChunk(chunk=text))
            await stream_queue.put(StreamChunk(chunk_type="done"))

    api = FastAPI()
    job = Producer(name="stream")
    register_stream(api, job, {job.name}, {})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        response = await client.post("/stream", json={})
        response.raise_for_status()
        data = [line[5:] async for line in response.aiter_lines() if line.startswith("data:")]
    assert StreamChunk.model_validate_json(data[0]).chunk == text
    assert data[1:] == ["[DONE]"]


def test_claude_block_identity_is_preserved():
    blocks = {}
    start = {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": "A"}}
    delta = {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "B"}}
    first = raw_event_to_chunk(start, block_states=blocks, message_id="message")
    second = raw_event_to_chunk(delta, block_states=blocks, message_id="message")
    assert first.block_id == second.block_id and second.chunk == "B"
