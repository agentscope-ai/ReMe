"""Exercise the remote clients with bounded, in-process responses."""

import json

import httpx
import pytest
from reme_app import Application, FlowError, Response
from reme_app.components.service_client import HttpServiceClient
from reme_app.services.http import HttpService


@pytest.mark.parametrize(
    "status, payload",
    [
        (401, {"detail": "unauthorized"}),
        (503, {"detail": "unavailable"}),
        (503, {"success": True, "answer": "gateway"}),
        (200, {"detail": "unexpected"}),
        (200, {"success": "false"}),
        (200, {"success": False}),
    ],
)
async def test_http_rejects_unrecognized_responses(status, payload):
    client = HttpServiceClient(settings={"url": "http://test"})
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=payload))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client.client:
        with pytest.raises(FlowError if status == 200 else httpx.HTTPStatusError):
            await client.call("version")


async def test_http_preserves_job_failures_and_discovers_builtin_help(monkeypatch):
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)
    with pytest.raises(ValueError, match="duplicate jobs.help"):
        Application(jobs={"help": {"steps": [{"backend": "version_step"}]}})
    client = HttpServiceClient(settings={"url": "http://test"})
    async with (
        Application(service={"mcp": {"enabled": False}}, jobs={"help": {"defaults": {"name": "version"}}}) as app,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=HttpService(app).api), base_url="http://test"
        ) as client.client,
    ):
        assert (await client.call("version")).answer == app.version
        assert (await client.call("help")).answer["name"] == "version"
        assert {row["name"] for row in await client.list_actions()} == {"version", "health_check", "help"}
        for name, params, code in (("unknown", {}, "not_found"), ("version", {"bad": 1}, "invalid_request")):
            failure = await client.call(name, **params)
            assert not failure.success and failure.metadata["error"]["code"] == code
            (terminal,) = [chunk async for chunk in client.stream(name, **params)]
            assert terminal.event == "done" and not terminal.data.success
            assert terminal.data.metadata["error"]["code"] == code


@pytest.mark.parametrize("success", [True, False])
async def test_stream_yields_immediately_and_releases_connection_before_done(success):
    observed = []
    result = Response(answer="hello") if success else Response().fail(FlowError("failed"))

    class Feed(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b': ping\n\ndata: {"event":"data","data":"hel'
            yield b'lo"}\n\n'
            assert observed == ["hello"]
            yield b'data: {"event":"done","data":' + result.model_dump_json().encode() + b"}\n\n"

        async def aclose(self):
            self.closed = True

    feed = Feed()

    def respond(request):
        assert request.headers["accept"] == "text/event-stream"
        assert request.url.path == "/jobs/report"
        assert json.loads(request.content) == {"job": "daily"}
        return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"}, stream=feed)

    client = HttpServiceClient(settings={"url": "http://test"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://test") as client.client:
        async for chunk in client.stream("report", job="daily"):
            if chunk.event == "data":
                observed.append(chunk.data)
            else:
                assert feed.closed and chunk.data == result
                observed.append("done")
        assert observed == ["hello", "done"]


@pytest.mark.parametrize(
    "body, error",
    [
        ('data: {"event":"data","data":"partial"}\n\n', "incomplete_stream"),
        ('data: {"event":"done","data":{}}\n\n', "invalid_response"),
        ('data: {"data":"missing event"}\n\n', "invalid_response"),
        ("data: broken\n\n", "invalid_response"),
    ],
)
async def test_stream_rejects_incomplete_or_invalid_events(body, error):
    client = HttpServiceClient(settings={"url": "http://test"})
    reply = httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: reply), base_url="http://test"
    ) as client.client:
        with pytest.raises(FlowError, match=error):
            _ = [chunk async for chunk in client.stream("version")]


async def test_http_forwards_a_request_field_named_job():
    def respond(request):
        assert request.headers["accept"] == "application/json"
        assert request.url.path == "/jobs/report"
        assert json.loads(request.content) == {"job": "daily"}
        return httpx.Response(200, json={"success": True, "answer": "daily"})

    client = HttpServiceClient(settings={"url": "http://test"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://test") as client.client:
        assert (await client.call("report", job="daily")).answer == "daily"
