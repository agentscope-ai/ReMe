"""The gateway owns its upstream response through every ASGI exit path."""

# pylint: disable=missing-function-docstring,redefined-outer-name

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from starlette.requests import Request

from reme.daemon.service import build_gateway


class Upstream(httpx.AsyncByteStream):
    """Mock the network boundary, including asynchronous connection release."""

    def __init__(self):
        self.closed = False

    async def __aiter__(self):
        yield b": keep-alive\n\n"
        await asyncio.Event().wait()

    async def aclose(self):
        await asyncio.sleep(0)
        self.closed = True


@pytest.fixture
def gateway_response(monkeypatch):
    async def create():
        stream = Upstream()
        upstream = httpx.Response(200, stream=stream, headers={"Content-Type": "text/event-stream"})
        transport = SimpleNamespace(send=AsyncMock(return_value=upstream))
        monkeypatch.setattr("reme.daemon.service.httpx.AsyncClient", lambda **_: transport)
        app = build_gateway(SimpleNamespace(port=1234), None)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/stream",
            "raw_path": b"/stream",
            "query_string": b"",
            "headers": [],
            "scheme": "http",
            "server": ("localhost", 2333),
        }
        response = await app.routes[-1].endpoint(Request(scope), "stream")
        return response, stream, scope

    return create


@pytest.mark.asyncio
async def test_failure_to_send_response_headers_closes_the_upstream(gateway_response):
    response, stream, scope = await gateway_response()
    scope["asgi"] = {"spec_version": "2.4"}

    async def send(_message):
        raise OSError("client disconnected before response headers")

    with pytest.raises(Exception):
        await response(scope, AsyncMock(), send)
    assert stream.closed


@pytest.mark.asyncio
async def test_disconnect_closes_the_upstream_outside_the_cancelled_scope(gateway_response):
    response, stream, scope = await gateway_response()
    scope["asgi"] = {"spec_version": "2.3"}
    sent = asyncio.Event()

    async def send(message):
        if message["type"] == "http.response.body":
            sent.set()

    async def receive():
        await sent.wait()
        return {"type": "http.disconnect"}

    await asyncio.wait_for(response(scope, receive, send), 1)
    assert stream.closed
