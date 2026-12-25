"""An HTTP stream must release its producer before the request exits."""

import asyncio
from contextlib import nullcontext

import pytest
from fastapi import FastAPI
from starlette.requests import ClientDisconnect

from reme.jobs import StreamJob
from reme.schema import StreamChunk
from reme.services.http import routes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec, mode, error",
    [
        ("2.3", "broken", BrokenPipeError),
        ("2.4", "broken", ClientDisconnect),
        ("2.3", "disconnect", None),
        ("2.3", "waiting", None),
        ("2.4", "initial", ClientDisconnect),
        ("2.4", "heartbeat", ClientDisconnect),
        ("2.4", "cancel", asyncio.CancelledError),
        ("2.4", "cancel_waiting", asyncio.CancelledError),
        ("2.4", "broken_then_cancel", ClientDisconnect),
        ("2.4", "normal", None),
    ],
)
async def test_sse_request_owns_producer(make_app, tmp_path, monkeypatch, spec, mode, error):
    if mode == "heartbeat":
        monkeypatch.setattr(routes, "_SSE_HEARTBEAT_INTERVAL", 0.01)
    release = asyncio.Event()
    disconnect = asyncio.Event()
    sending = asyncio.Event()
    cleaning = asyncio.Event()
    finish = asyncio.Event()
    cancel_during_cleanup = mode in {"cancel", "cancel_waiting", "broken_then_cancel"}
    frames = []

    class Writer(StreamJob):
        async def _run_steps(self, context):
            self.producer = asyncio.current_task()
            try:
                await context.add_stream_chunk(StreamChunk(chunk="progress"))
                await release.wait()
                result = await app.run_job("shell", cmd="echo written > remefs://project/late.txt")
                assert result.success
            finally:
                if cancel_during_cleanup:
                    cleaning.set()
                    await finish.wait()

    api = FastAPI()
    job = Writer(name="write", stream_queue_size=1)
    routes.register_stream(api, job, {job.name}, {})
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec},
        "method": "POST",
        "path": "/write",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
    }
    posted = False

    async def receive():
        nonlocal posted
        if not posted:
            posted = True
            return {"type": "http.request", "body": b"{}"}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        frame = message.get("body", b"")
        frames.append(frame)
        if mode == "initial" and frame.startswith(b":"):
            sending.set()
            raise BrokenPipeError
        if mode == "heartbeat" and sending.is_set() and frame.startswith(b":"):
            raise BrokenPipeError
        if b"progress" not in frame:
            return
        sending.set()
        if mode == "normal":
            release.set()
        if mode in {"broken", "broken_then_cancel"}:
            raise BrokenPipeError
        if mode in {"disconnect", "waiting"}:
            disconnect.set()
        if mode in {"disconnect", "cancel"}:
            await asyncio.Event().wait()

    async with make_app() as app, asyncio.timeout(5):
        before = asyncio.all_tasks()
        request = asyncio.create_task(api(scope, receive, send))
        try:
            await sending.wait()
            if mode in {"cancel", "cancel_waiting"}:
                request.cancel("original")
            if cancel_during_cleanup:
                await cleaning.wait()
                request.cancel("second")
                await asyncio.sleep(0)
                assert not request.done()
                finish.set()
            with pytest.raises(error) if error else nullcontext() as caught:
                await request
            if mode in {"cancel", "cancel_waiting"}:
                assert caught.value.args == ("original",)
            # Keep any traceback alive. Closing the stream cannot depend on garbage collection.
            finished = job.producer.done()
            remaining = asyncio.all_tasks() - before
        finally:
            finish.set()
            release.set()
            if not request.done():
                request.cancel()
            await asyncio.gather(request, job.producer, return_exceptions=True)

        target = tmp_path / "workspace" / "project" / "late.txt"
        if mode == "normal":
            assert target.read_text().strip() == "written"
        else:
            assert not target.exists()
        assert finished and not remaining
        assert frames.count(b"data:[DONE]\n\n") == (1 if mode == "normal" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt, expected", [(True, "original"), (False, "during cleanup")])
async def test_stream_close_preserves_the_first_cancellation(interrupt, expected):
    started = asyncio.Event()
    cleaning = asyncio.Event()
    finish = asyncio.Event()

    class Producer(StreamJob):
        async def __call__(self, **kwargs):
            self.task = asyncio.current_task()
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await finish.wait()

    job = Producer()

    async def consumer():
        async with job.stream():
            await started.wait()
            if interrupt:
                await asyncio.Event().wait()

    async with asyncio.timeout(4):
        request = asyncio.create_task(consumer())
        try:
            await started.wait()
            if interrupt:
                request.cancel("original")
            await cleaning.wait()
            request.cancel("during cleanup")
            await asyncio.sleep(0)
            early = request.done()
            finish.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await request
            assert caught.value.args == (expected,)
            assert not early and job.task.done()
        finally:
            finish.set()
            await asyncio.gather(request, return_exceptions=True)
