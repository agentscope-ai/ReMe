"""Exercise HTTP framing with the client's line decoder."""

import httpx
import pytest
from fastapi import FastAPI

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
