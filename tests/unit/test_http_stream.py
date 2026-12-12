"""SSE keepalives protect silent model waits without changing job cancellation."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio

import pytest
from fastapi import FastAPI

from reme.components.job import StreamJob
from reme.components.service.http import HttpService
from reme.schema import Request, StreamChunk


@pytest.fixture
def stream_response(monkeypatch):
    monkeypatch.setattr("reme.components.service.http._SSE_HEARTBEAT_INTERVAL", 0.01)
    service = HttpService(mcp_enabled=False)
    service.service = FastAPI()

    async def response(run):
        class FixtureStream(StreamJob):
            async def __call__(self, **kwargs):
                await run(**kwargs)

        job = FixtureStream(name="fixture_stream", stream_queue_size=1)
        service._add_stream_job(job)
        return await service.service.routes[-1].endpoint(Request())

    return response


@pytest.mark.asyncio
async def test_silent_waits_send_comments_without_restart_or_lost_output(stream_response):
    ready, release = asyncio.Event(), asyncio.Event()
    starts = []

    async def run(stream_queue):
        starts.append(True)
        ready.set()
        await release.wait()
        await stream_queue.put(StreamChunk(chunk="answer"))
        await stream_queue.put(StreamChunk(chunk_type="done", done=True))

    response = await stream_response(run)
    assert not starts
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    body = response.body_iterator
    assert await anext(body) == b": keep-alive\n\n"
    await asyncio.wait_for(ready.wait(), 1)
    assert await asyncio.wait_for(anext(body), 1) == b": keep-alive\n\n"
    assert await asyncio.wait_for(anext(body), 1) == b": keep-alive\n\n"
    release.set()
    chunks = [chunk async for chunk in body]
    assert len(chunks) == 2
    assert b'"chunk":"answer"' in chunks[0]
    assert chunks[1] == b"data:[DONE]\n\n"
    assert starts == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_for_job", [False, True])
async def test_closing_after_a_heartbeat_leaves_no_producer_or_queue_waiter(stream_response, wait_for_job):
    tasks = asyncio.all_tasks()
    closed = asyncio.Event()

    async def run(**_kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    body = (await stream_response(run)).body_iterator
    await anext(body)
    if wait_for_job:
        await asyncio.wait_for(anext(body), 1)
    await body.aclose()
    if wait_for_job:
        assert closed.is_set()
    assert asyncio.all_tasks() == tasks


@pytest.mark.asyncio
async def test_producer_failure_is_not_hidden_by_heartbeats(stream_response):
    async def run(**_kwargs):
        raise RuntimeError("fixture failure")

    body = (await stream_response(run)).body_iterator
    await anext(body)
    with pytest.raises(RuntimeError, match="fixture failure"):
        await anext(body)


@pytest.mark.asyncio
async def test_asgi_disconnect_cancels_and_joins_the_silent_job(stream_response):
    started, closed, disconnect = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def run(**_kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    async def receive():
        await started.wait()
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            disconnect.set()

    response = await stream_response(run)
    await asyncio.wait_for(response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send), 1)
    assert closed.is_set()
