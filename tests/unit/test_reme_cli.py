"""Resolve jobs before allowing the ReMe CLI to use client data."""

import io
import json
import sys
from functools import partial

import httpx
import pytest

from reme import ReMe
from reme_app import FlowError
from reme_app.services.cli import cli


@pytest.fixture
def reports(monkeypatch):
    calls = []
    source = io.StringIO("client input")
    monkeypatch.setattr(sys, "stdin", source)
    monkeypatch.setenv("REME_URL", "http://example.invalid")

    def reply(request):
        body = json.loads(request.content)
        calls.append((request.url.path, body, request.headers["accept"]))
        if request.url.path == "/jobs/help":
            assert set(body) == {"name"}
            assert source.tell() == 0
            return httpx.Response(
                200, json={"success": True, "answer": {"name": body["name"], "full_name": "reports." + body["name"]}}
            )
        response = {"success": True, "answer": "ok"}
        if request.headers["accept"] == "text/event-stream":
            event = json.dumps({"event": "done", "data": response})
            return httpx.Response(200, text=f"data: {event}\n\n", headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=response)

    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(reply)))
    return calls, source


@pytest.mark.parametrize("job", ["upload", "download"])
@pytest.mark.parametrize("args", [["local_path=/client/only"], ["--stdin", "local_path"]])
async def test_transfer_short_name_keeps_client_fields_local(reports, job, args):
    calls, source = reports
    with pytest.raises(FlowError, match="Client-only input"):
        await cli(ReMe, [job, *args])
    assert calls == [("/jobs/help", {"name": job}, "application/json")]
    assert source.tell() == 0


async def test_short_name_keeps_output_options(reports, tmp_path):
    calls, source = reports
    output = tmp_path / "output"
    options = ["name=alpha", "--stream", "--json", "--output", str(output)]
    assert (await cli(ReMe, ["upload", *options]))["answer"] == "ok"
    assert output.read_text() == "ok"
    assert calls == [
        ("/jobs/help", {"name": "upload"}, "application/json"),
        ("/jobs/upload", {"name": "alpha"}, "text/event-stream"),
    ]
    assert source.tell() == 0


async def test_qualified_job_cannot_bypass_client_input_checks(reports):
    calls, source = reports
    with pytest.raises(FlowError, match="short Job name"):
        await cli(ReMe, ["reports.upload", "--stdin", "local_path"])
    assert not calls
    assert source.tell() == 0


async def test_other_plugins_control_their_own_fields(reports):
    calls, source = reports
    await cli(ReMe, ["shell", "--json"])
    assert source.tell() == 0
    await cli(ReMe, ["shell", "--stdin", "text", "--json"])
    assert calls == [
        ("/jobs/help", {"name": "shell"}, "application/json"),
        ("/jobs/shell", {}, "application/json"),
        ("/jobs/help", {"name": "shell"}, "application/json"),
        ("/jobs/shell", {"text": "client input"}, "application/json"),
    ]


async def test_local_short_name_rejects_client_only_input_before_read(tmp_path, monkeypatch):
    source = io.StringIO("client input")
    monkeypatch.setattr(sys, "stdin", source)
    config = tmp_path / "reports.yaml"
    config.write_text("jobs: {upload: {steps: [{backend: version_step}]}}")
    args = ["run", f"config={config}", f"workspace.root={tmp_path}"]
    with pytest.raises(FlowError, match="Client-only input"):
        await cli(ReMe, [*args, "upload", "--stdin", "local_path"])
    assert source.tell() == 0
    assert (await cli(ReMe, [*args, "upload", "--json"]))["answer"] == ReMe.version
