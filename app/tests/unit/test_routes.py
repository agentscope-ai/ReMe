"""The same Application owns custom routes, Job scope and the server lifetime."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import uvicorn
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from reme_app import Application, BaseStep, FlowError, register
from reme_app.config import RuntimePlan
from reme_app.core import Caller
from reme_app.core.access import current_caller
from reme_app.daemon.worker import _serve
from reme_app.services.http import HttpService
from starlette.responses import StreamingResponse
from starlette.websockets import WebSocketDisconnect


@register("inspect_caller")
class InspectCaller(BaseStep):
    async def execute(self, ctx):
        caller = current_caller.get()
        hidden = await ctx.app.call("version")
        return [caller.protocol, caller.subject, hidden.metadata["error"]["code"]]


class Routed(Application):
    backends = (sys.modules[__name__],)

    @classmethod
    def register_routes(cls, routes):
        routes.http("GET", "/api/check", cls.check)
        routes.websocket("/api/check", cls.socket)

    async def check(self, request):
        async def body():
            async for chunk in self.stream("inspect"):
                if chunk.event == "done":
                    yield json.dumps(chunk.data.answer)

        return StreamingResponse(body())

    async def socket(self, socket):
        await socket.accept()
        async for _ in socket.iter_text():
            result = await self.call("inspect")
            await socket.send_json(result.answer)

    async def wrong_signature(self):
        pass

    @staticmethod
    async def not_bound(self, socket):
        pass


@pytest.mark.parametrize("path", ["/jobs/demo", "/api", "/api/", "/api/a/", "/api/{x}", "/api/..", "/api/a?b"])
def test_invalid_path(path):
    class Invalid(Routed):
        @classmethod
        def register_routes(cls, routes):
            routes.websocket(path, cls.socket)

    with pytest.raises(ValueError, match="fixed route"):
        Invalid.plan({})


@pytest.mark.parametrize(
    "declare, error",
    [
        (lambda r, c: r.http("CONNECT", "/api/check", c.check), "method"),
        (lambda r, c: r.http("get", "/api/check", c.check), "Duplicate"),
        (lambda r, c: r.http("HEAD", "/api/check", c.check), "Duplicate"),
        (lambda r, c: r.websocket("/api/check", c.socket), "Duplicate"),
        (lambda r, c: r.websocket("/api/new", c.wrong_signature), "Expected"),
        (lambda r, c: r.websocket("/api/new", c.not_bound), "instance method"),
        (lambda r, c: r.websocket("/api/new", c.register_routes), "instance method"),
        (lambda r, c: r.websocket("/api/new", c.stream), "instance method"),
    ],
)
def test_invalid_declaration(declare, error):
    class Invalid(Routed):
        @classmethod
        def register_routes(cls, routes):
            super().register_routes(routes)
            declare(routes, cls)

    with pytest.raises(ValueError, match=error):
        Invalid.plan({})


def test_plan_restore_rechecks_routes_and_backend(monkeypatch):
    plan = Routed.plan({})
    assert RuntimePlan.restore(Routed, plan.payload).routes == (
        ("GET", "/api/check", "check"),
        ("WEBSOCKET", "/api/check", "socket"),
    )
    assert "/api/check" not in plan.mcp_tools.values()
    with monkeypatch.context() as patch:
        patch.setattr("reme_app.config.routes.find_spec", lambda module: None)
        with pytest.raises(ValueError, match="backend"):
            Routed.plan({})
        assert Application.plan({}).routes == ()
    monkeypatch.setattr(Routed, "register_routes", classmethod(lambda cls, routes: None))
    with pytest.raises(FlowError, match="routes changed"):
        RuntimePlan.restore(Routed, plan.payload)


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("APPLICATION_TOKEN", "secret")
    (tmp_path / "index.html").write_text("Home")
    return Routed(
        service={"mcp": {"enabled": False}, "web": {"enabled": True, "static_dir": str(tmp_path)}},
        jobs={"inspect": {"steps": [{"backend": "inspect_caller"}]}, "version": {"expose": False}},
    )


def test_custom_routes_do_not_accept_studio_auth_or_lose_to_the_spa(app):
    with TestClient(HttpService(app).api) as client:
        for header in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic c3R1ZGlvOnNlY3JldA=="}):
            assert client.get("/api/check", headers=header).status_code == 401
            with (
                pytest.raises(WebSocketDisconnect) as denied,
                client.websocket_connect("/api/check", headers=header),
            ):
                pytest.fail("unauthorized handshake")
            assert denied.value.code == 1008
        token = {"Authorization": "Bearer secret"}
        assert client.head("/api/check", headers=token).status_code == 200
        with client.websocket_connect("/api/check", headers=token) as ws:
            for _ in range(2):
                ws.send_json({"protocol": "sdk", "subject": "local"})
                assert ws.receive_json() == ["websocket", "admin", "not_found"]
                assert client.get("/api/check", headers=token).json() == ["http", "admin", "not_found"]
        assert client.get("/", auth=("studio", "secret")).text == "Home"
    assert not app.started


async def test_response_lifetime_restores_previous_caller(app):
    original = Caller("host", "sdk")
    token = current_caller.set(original)
    try:
        async with AsyncClient(transport=ASGITransport(app=HttpService(app).api), base_url="http://test") as client:
            client.headers.update({"Authorization": "Bearer secret"})
            assert (await client.get("/api/check")).status_code == 503
            async with app:
                assert (await client.get("/api/check")).json() == ["http", "admin", "not_found"]
                assert current_caller.get() is original
                assert app.scope == Caller()
                assert (await app.call("version")).success
    finally:
        current_caller.reset(token)


async def test_failed_first_heartbeat_releases_both_protocols_without_blocking_lifespan(app, monkeypatch):
    failed = asyncio.Event()

    async def heartbeat(**summary):
        await failed.wait()
        raise FlowError("daemon_unavailable")

    app.daemon = SimpleNamespace(
        schedules=AsyncMock(return_value={"paused": [], "drained": False}),
        heartbeat=heartbeat,
    )

    async def startup(self, sockets=None):
        self.started = True

    async def serve(self):
        handler = self.config.app
        incoming = asyncio.Queue()
        outgoing = asyncio.Queue()
        lifespan = asyncio.create_task(handler({"type": "lifespan"}, incoming.get, outgoing.put))
        await incoming.put({"type": "lifespan.startup"})
        assert (await outgoing.get())["type"] == "lifespan.startup.complete"
        await self.startup()
        http = asyncio.create_task(handler({"type": "http"}, incoming.get, outgoing.put))
        ws = asyncio.create_task(handler({"type": "websocket"}, incoming.get, outgoing.put))
        await asyncio.sleep(0)
        assert not (http.done() or ws.done())
        failed.set()
        await asyncio.gather(http, ws)
        messages = {msg["type"]: msg for msg in [await outgoing.get() for _ in range(3)]}
        assert messages["http.response.start"]["status"] == 503
        assert messages["websocket.close"]["code"] == 1013
        assert self.should_exit
        await incoming.put({"type": "lifespan.shutdown"})
        await lifespan
        assert (await outgoing.get())["type"] == "lifespan.shutdown.complete"

    monkeypatch.setattr(uvicorn.Server, "startup", startup)
    monkeypatch.setattr(uvicorn.Server, "serve", serve)
    await asyncio.wait_for(_serve(app), 5)
