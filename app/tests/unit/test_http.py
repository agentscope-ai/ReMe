"""Check JSON, SSE and request cancellation on the public HTTP route."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import Request as HttpRequest
from fastapi.responses import StreamingResponse
from httpx import ASGITransport, AsyncClient
from reme_app import Application, BaseStep, FlowError, Request, Response, register
from reme_app.core import Caller
from reme_app.core.access import current_caller
from reme_app.services import Access
from reme_app.services.http import HttpService
from reme_app.services.restart import RestartHandoff, record_restart


def http_client(app):
    return AsyncClient(transport=ASGITransport(app=HttpService(app).api), base_url="http://test")


class Input(Request):
    text: str = "message"


@register("produce")
class Produce(BaseStep):
    input_model = Input

    async def execute(self, ctx):
        ctx.app.count += 1
        await ctx.emit(ctx.request.text)
        if ctx.request.text == "fail":
            raise FlowError("example")
        if ctx.request.text == "wait":
            ctx.app.entered.set()
            try:
                await ctx.app.release.wait()
            finally:
                ctx.app.cleaned.set()
        return {"text": ctx.request.text}


class Service(Application):
    backends = (sys.modules[__name__],)

    def __init__(self, cancel=True):
        super().__init__(
            service={"mcp": {"enabled": False}},
            jobs={
                "produce": {"steps": [{"backend": "produce"}], "cancel_on_disconnect": cancel},
                "secret": {"steps": [{"backend": "produce"}], "expose": False},
            },
        )
        self.count = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.cleaned = asyncio.Event()


class Operation(Request):
    action: str


@register("operation")
class OperationStep(BaseStep):
    input_model = Operation

    async def execute(self, ctx):
        return {"operation": ctx.request.action}


class Local(Application):
    backends = (sys.modules[__name__],)


async def test_local_job_does_not_inherit_daemon_behavior():
    config = {"jobs": {"manage_service": {"steps": [{"backend": "operation"}]}}}
    plan = Local.plan(config, overrides={"jobs": {"manage_service": {"expose": False}}})
    assert not plan.config.jobs["manage_service"].expose

    async with Local(**config) as app, http_client(app) as client:
        response = await client.post("/jobs/manage_service", json={"action": "restart"})
        assert response.status_code == 200
        assert response.json()["answer"] == {"operation": "restart"}


async def test_single_token_and_hidden_job(monkeypatch):
    monkeypatch.setenv("APPLICATION_TOKEN", "test")
    async with Service() as app, http_client(app) as client:
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            assert (await client.post("/jobs/produce", headers=headers)).status_code == 401
        client.headers.update({"Authorization": "Bearer test"})
        assert (await client.post("/jobs/produce")).status_code == 200
        assert (await client.post("/jobs/secret")).status_code == 404
        assert (await client.post("/jobs/help", json={"name": "secret"})).status_code == 404
        assert (await client.post("/produce")).status_code == 404
        assert (await client.post("/api/produce")).status_code == 404
        assert (await app.call("secret")).success
        assert app.count == 2


async def test_http_hook_and_deferred_body_keep_the_authenticated_caller(monkeypatch):
    monkeypatch.setenv("APPLICATION_TOKEN", "test")

    class Custom(Service):
        async def http_response(self, job, request, caller):
            assert current_caller.get() == caller == Caller("admin", "http")
            hidden = await self.call("secret")
            assert hidden.metadata["error"]["code"] == "not_found"

            async def body():
                async for chunk in self.stream("secret"):
                    assert chunk.event == "done"
                    yield chunk.data.metadata["error"]["code"]

            return StreamingResponse(body())

    async with Custom() as app, http_client(app) as client:
        response = await client.post("/jobs/produce", headers={"Authorization": "Bearer test"})
        assert response.text == "not_found"
        assert current_caller.get() is None
        assert app.count == 0
        assert (await app.call("secret")).success


async def test_json_and_events(monkeypatch):
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)
    async with Service() as app, http_client(app) as client:
        result = (await client.post("/jobs/produce")).json()
        assert result["answer"] == {"text": "message"}
        client.headers.update({"accept": "text/event-stream"})
        invalid = await client.post("/jobs/produce", json={"bad": 1})
        assert invalid.status_code == 422
        assert not invalid.json()["success"]
        for text in ("message", "fail"):
            reply = await client.post("/jobs/produce", json={"text": text})
            chunks = [json.loads(s.removeprefix("data: ")) for s in reply.text.splitlines() if s]
            assert [c["event"] for c in chunks] == ["data", "done"]
            assert chunks[0]["data"] == text
            assert chunks[1]["data"]["success"] == (text == "message")
        assert app.count == 3
        assert len(app.job_manager.history.finished["produce"]) == 3
        version = await client.post("/jobs/version")
        assert version.text.count('"event":"done"') == 1


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("accept", [b"text/event-stream", b"application/json"])
async def test_disconnect(monkeypatch, cancel, accept):
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)
    async with Service(cancel) as app:
        queue = asyncio.Queue()
        queue.put_nowait({"type": "http.request", "body": b'{"text":"wait"}', "more_body": False})
        sent = []

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "method": "POST",
            "path": "/jobs/produce",
            "headers": [(b"accept", accept)],
            "query_string": b"",
            "scheme": "http",
            "http_version": "1.1",
        }
        request = asyncio.create_task(HttpService(app).api(scope, queue.get, send))
        await asyncio.wait_for(app.entered.wait(), 2)
        queue.put_nowait({"type": "http.disconnect"})
        await asyncio.wait_for(request, 2)
        if cancel:
            await asyncio.wait_for(app.cleaned.wait(), 2)
        else:
            assert not app.cleaned.is_set()
            app.release.set()
            await asyncio.wait_for(app.cleaned.wait(), 2)
        assert app.count == 1


@pytest.mark.parametrize("cancel", [False, True])
async def test_stream_send_failure(monkeypatch, cancel):
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)
    async with Service(cancel) as app:
        receive = AsyncMock(return_value={"type": "http.request", "body": b'{"text":"wait"}'})
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "POST",
            "path": "/jobs/produce",
            "headers": [(b"accept", b"text/event-stream")],
            "query_string": b"",
            "scheme": "http",
            "http_version": "1.1",
        }

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                await asyncio.wait_for(app.entered.wait(), 2)
                raise RuntimeError("send failed")

        with pytest.raises(RuntimeError, match="send failed"):
            await HttpService(app).api(scope, receive, send)
        assert app.cleaned.is_set() is cancel
        if not cancel:
            app.release.set()
            await asyncio.wait_for(app.cleaned.wait(), 2)


def restart_reply(*, success=True, state="reserved", restart_id="next"):
    return Response(success=success, answer={"state": state, "restart_id": restart_id}).model_dump_json().encode()


@pytest.mark.parametrize(
    "status, disconnected, body, confirmed",
    [
        (200, False, restart_reply(), True),
        (202, False, restart_reply(), True),
        (202, True, restart_reply(), False),
        (500, False, restart_reply(), False),
        (200, False, b'{"error":"failed"}', False),
        (200, False, b'{"error":{"message":"failed next"}}', False),
        (200, False, restart_reply(success=False), False),
        (200, False, restart_reply(restart_id="next-other"), False),
        (200, False, restart_reply(state="expired"), False),
        (200, False, restart_reply()[:-1], False),
        (200, False, b'data: {"event":"data","data":' + restart_reply() + b"}\n\n", False),
    ],
)
async def test_restart_requires_a_complete_successful_reply(status, disconnected, body, confirmed):
    daemon = AsyncMock()
    scope = {"type": "http", "method": "POST"}
    receive = AsyncMock(return_value={"type": "http.disconnect" if disconnected else "http.request"})

    async def respond(scope, receive, send):
        receipt = Response(
            metadata={"job": "manage_service", "action": "restart"},
            answer={"state": "reserved", "restart_id": "next"},
        )
        assert record_restart(HttpRequest(scope), receipt)
        await send({"type": "http.response.start", "status": status})
        # Split the identifier itself so neither frame alone can confirm the restart.
        split = body.index(b"next") + 2 if b"next" in body else len(body) // 2
        await send({"type": "http.response.body", "body": body[:split], "more_body": True})
        daemon.confirm_restart.assert_not_awaited()
        await send({"type": "http.response.body", "body": body[split:]})

    async def write(message):
        daemon.confirm_restart.assert_not_awaited()

    await RestartHandoff(respond, daemon)(scope, receive, write)
    if confirmed:
        daemon.confirm_restart.assert_awaited_once_with("next")
    else:
        daemon.confirm_restart.assert_not_awaited()


@pytest.mark.parametrize("accept", ["application/json", "text/event-stream"])
async def test_drain_still_allows_public_status_queries(monkeypatch, accept):
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)
    async with Service() as app, http_client(app) as client:
        app.drained = True
        client.headers["accept"] = accept
        for name in ("version", "health_check", "help"):
            response = await client.post("/jobs/" + name)
            assert response.status_code == 200
            if accept == "text/event-stream":
                item = json.loads(response.text.removeprefix("data: "))
                assert item["event"] == "done" and item["data"]["success"]
            else:
                assert response.json()["success"]
        response = await client.post("/jobs/produce")
        assert response.status_code == 503
        assert response.json()["metadata"]["error"]["code"] == "draining"
        assert app.count == 0


@pytest.mark.parametrize("accept", ["application/json", "text/event-stream"])
async def test_restart_defaults_honor_if_match_and_confirm_delivery(monkeypatch, accept):
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)

    async def reserve(request, *, caller):
        assert caller.protocol == "http"
        if request.expected_worker_id != "current":
            raise FlowError("stale_worker")
        return {"state": "reserved", "restart_id": "receipt"}

    daemon = SimpleNamespace(
        is_started=True, manage_service=AsyncMock(side_effect=reserve), confirm_restart=AsyncMock()
    )
    app = Application(
        daemon_client=daemon,
        worker_id="current",
        service={"mcp": {"enabled": False}},
        jobs={"manage_service": {"expose": True, "defaults": {"action": "restart"}}},
    )
    async with app, http_client(app) as client:
        client.headers.update({"Accept": accept, "If-Match": '"old"'})
        stale = await client.post("/jobs/manage_service", json={})
        assert stale.status_code == 409 and stale.json()["metadata"]["error"]["code"] == "stale_worker"
        client.headers["If-Match"] = '"current"'
        conflict = await client.post("/jobs/manage_service", json={"expected_worker_id": "old"})
        assert conflict.status_code == 409
        daemon.manage_service.assert_not_awaited()
        daemon.confirm_restart.assert_not_awaited()
        response = await client.post("/jobs/manage_service", json={})
        assert response.status_code == (200 if accept == "text/event-stream" else 202)
        assert "receipt" in response.text
        daemon.confirm_restart.assert_awaited_once_with("receipt")


def test_only_loopback_permits_an_empty_token(monkeypatch):
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)
    with pytest.raises(ValueError, match="authentication"):
        Access(Application(service={"host": "0.0.0.0"}))
    assert Access(Application()).authenticate({}, "http").protocol == "http"


async def test_relay_endpoint_uses_its_host_application(tmp_path):
    class Orders(Application):
        app_name = "order-api"

    relay = {"backend": "bailian", "settings": {"base_url": "https://example.invalid"}}
    async with Orders(launch=tmp_path, components={"anthropic_relay": {"default": relay}}) as app:
        component = await app.component("anthropic_relay")
        path = component.bind_endpoint("[::1]", 8443, tls=True)
        assert path.startswith("/_order-api/anthropic/")
        assert component.endpoint == f"https://[::1]:8443{path}"
        assert component.bind_endpoint("0.0.0.0", 8080, tls=False) == path
        assert component.endpoint == f"http://127.0.0.1:8080{path}"
