import json
import sys
from functools import partial

import httpx
import pytest
from pydantic import ValidationError
from reme_app import Application, BaseStep, BaseTask, FlowError, Request, register
from reme_app.daemon.supervisor import Supervisor
from reme_app.schema import ManageJobsRequest
from reme_app.services.cli import cli, run_cli


def mock_http(monkeypatch, handler):
    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", client)


@pytest.mark.parametrize("job", ["", "job=x", " "])
async def test_invalid_local_job_never_starts_daemon(job, monkeypatch):
    async def unexpected_start(self):
        pytest.fail("A job argument must never start the daemon")

    monkeypatch.setattr(Supervisor, "run", unexpected_start)
    with pytest.raises(FlowError, match="job"):
        await cli(Application, ["run", job])


@pytest.mark.parametrize(
    "body", [{"detail": "not found"}, {"success": False, "answer": None, "metadata": {"error": {"code": "not_found"}}}]
)
def test_remote_http_errors_exit_unsuccessfully(body, monkeypatch, capsys):
    mock_http(monkeypatch, lambda request: httpx.Response(404, json=body))
    monkeypatch.setattr(sys, "argv", ["application", "query"])
    with pytest.raises(SystemExit) as error:
        run_cli(Application)
    assert error.value.code == 1
    captured = capsys.readouterr()
    if "success" in body:
        assert json.loads(captured.out) == body
    else:
        assert "404" in captured.err


def test_validation_location_without_input(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["application", "config", "check", "service.port=sample-value"])
    with pytest.raises(SystemExit):
        run_cli(Application)
    error = capsys.readouterr().err
    assert "service.port" in error
    assert "sample-value" not in error


def test_duplicate_config_key_includes_filename_and_line(tmp_path):
    from reme_app.config import read_config

    path = tmp_path / "duplicate.yaml"
    path.write_text("service:\n  port: 8080\n  port: 8090\n")
    with pytest.raises(FlowError, match=r"duplicate\.yaml.*line 3"):
        read_config(path)
    path.write_text("service: &base\n  port: 8080\nexample:\n  <<: *base\n  port: 8090\n")
    assert read_config(path)["example"]["port"] == 8090


async def test_management_cursor_round_trip(tmp_path):
    cfg = tmp_path / "app.yaml"
    cfg.write_text("jobs: {manage_jobs: {expose: true}}")
    args = ["run", "config=" + str(cfg), "manage_jobs", "--json", "action=list", "limit=2"]
    first = await cli(Application, args)
    assert isinstance(first, dict)
    cursor = first["answer"]["next_cursor"]
    second = await cli(Application, [*args, f"cursor={cursor}"])
    assert isinstance(second, dict)
    assert len(second["answer"]["items"]) == 2
    assert first["answer"]["items"] != second["answer"]["items"]
    with pytest.raises(ValidationError):
        ManageJobsRequest.validate({"action": "list", "cursor": True})


async def test_output_is_a_client_option_for_local_and_remote_jobs(tmp_path, monkeypatch):
    out = tmp_path / "results/with spaces.txt"
    result = await cli(Application, ["run", "version", "--output", str(out)])
    assert result is None
    assert out.read_text(encoding="utf-8") == Application.version

    def echo(request):
        assert request.url.path == "/jobs/lookup"
        assert json.loads(request.content) == {"output": "business", "cursor": 2}
        return httpx.Response(200, json={"success": True, "answer": ["中文", 2]})

    mock_http(monkeypatch, echo)
    await cli(Application, ["lookup", "output=business", "cursor=2", f"--output={out}"])
    assert json.loads(out.read_text(encoding="utf-8")) == ["中文", 2]
    with pytest.raises(FlowError, match="not_found"):
        await cli(Application, ["run", "unknown", "--output", str(out)])
    assert json.loads(out.read_text(encoding="utf-8")) == ["中文", 2]


async def test_output_rejects_symlinks(tmp_path, symlink):
    link = tmp_path / "link"
    symlink(link, tmp_path / "result")
    with pytest.raises(FlowError, match="regular output file"):
        await cli(Application, ["run", "version", "--output", str(link)])


async def test_output_requires_done(tmp_path, monkeypatch, capsys):
    path = tmp_path / "answer.txt"
    path.write_text("old")
    events: list[dict] = [{"event": "data", "data": "progress"}]

    def reply(request):
        assert request.headers["accept"] == "text/event-stream"
        lines = "".join("data: " + json.dumps(item) + "\n\n" for item in events)
        return httpx.Response(200, content=lines, headers={"content-type": "text/event-stream"})

    mock_http(monkeypatch, reply)
    args = ["answer", "--output", str(path), "--stream", "--json"]
    with pytest.raises(FlowError, match="incomplete_stream"):
        await cli(Application, args)
    assert path.read_text() == "old"
    events.append({"event": "done", "data": {"success": True, "answer": False, "metadata": {}}})
    assert (await cli(Application, args))["answer"] is False
    assert path.read_text() == "false"
    captured = capsys.readouterr()
    assert not captured.out
    assert "progress" in captured.err


async def test_remote_stdin_checks_visibility_before_read(monkeypatch):
    import io

    stream = io.TextIOWrapper(io.BytesIO(b"  a\r\nb\n"))
    monkeypatch.setattr(sys, "stdin", stream)
    requests = []

    def reply(request):
        requests.append(request.url.path)
        assert request.url.host == "explicit"
        body = json.loads(request.content)
        if request.url.path == "/jobs/help":
            assert stream.tell() == 0
            if body["name"] == "hidden":
                return httpx.Response(404, json={"success": False, "metadata": {"error": {"code": "not_found"}}})
            return httpx.Response(200, json={"success": True, "answer": {"name": "read", "full_name": "news.read"}})
        assert body == {"text": "  a\r\nb\n", "host": "host", "port": 43, "url": "input"}
        return httpx.Response(200, json={"success": True, "answer": "ok"})

    monkeypatch.setenv("APPLICATION_URL", "http://environment")
    mock_http(monkeypatch, reply)
    opts = ["--stdin", "text", "--json", "--url", "http://explicit"]
    assert not (await cli(Application, ["hidden", *opts]))["success"]
    assert stream.tell() == 0
    assert (await cli(Application, ["read", *opts, "host=host", "port=43", "url=input"]))["success"]
    assert requests == ["/jobs/help", "/jobs/help", "/jobs/read"]


@pytest.mark.parametrize("flags", ["expose=false", "enabled=false"])
async def test_job_visibility(flags):
    with pytest.raises(FlowError, match="not_found"):
        await cli(Application, ["run", "jobs.version." + flags, "version"])


async def test_cli_stdin_errors(monkeypatch):
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    for extra, error in (([], "empty"), (["name=x"], "duplicate")):
        with pytest.raises(FlowError, match=error):
            await cli(Application, ["run", "help", "--stdin", "name", *extra])


async def test_base_url_priority(monkeypatch):
    async def discover(*args):
        return {"url": "http://instance"}

    current = []

    def serve(request):
        current.append(request.url.host)
        return httpx.Response(200, json={"success": True, "answer": "ok"})

    monkeypatch.setattr("reme_app.services.cli.daemon", discover)
    mock_http(monkeypatch, serve)
    monkeypatch.setenv("APPLICATION_URL", "http://environment")
    await cli(Application, ["query"])
    monkeypatch.delenv("APPLICATION_URL")
    await cli(Application, ["query"])
    assert current == ["environment", "instance"]


async def test_daemon_locates_the_launch_workspace(tmp_path, monkeypatch):
    from reme_app.core import Paths
    from reme_app.schema import Workspace

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.yaml").write_text('workspace: {root: "${DEMO_DIR}"}\n')
    (tmp_path / "local.env").write_text("DEMO_DIR=custom\n")
    endpoint = Paths.resolve(Application.app_name, Workspace(root="custom")).socket
    endpoint.parent.mkdir(parents=True)
    endpoint.write_text('{"port": 12345}')

    async def send(endpoint, op, **kwargs):
        return endpoint["port"]

    monkeypatch.setattr("reme_app.daemon.channel.send", send)
    args = ["daemon", "status", "config=app.yaml", "--env-file", "local.env"]
    assert await cli(Application, args) == 12345


async def test_invalid_service_is_rejected_before_a_request(monkeypatch):
    config = {"service": ["invalid"]}
    monkeypatch.setattr("reme_app.services.cli.locate", lambda *_: config)
    with pytest.raises(FlowError, match="service must be a mapping"):
        Application.plan(config)
    with pytest.raises(FlowError, match="service must be a mapping"):
        await cli(Application, ["query", "--url", "http://explicit"])


async def test_remote_cli_honors_the_configured_token_name(monkeypatch):
    class Client(Application):
        app_name = "client"

    def reply(request):
        assert request.headers.get("Authorization") == "Bearer selected"
        return httpx.Response(200, json={"success": True, "answer": "ok"})

    monkeypatch.setenv("APPLICATION_TOKEN", "selected")
    monkeypatch.setenv("CLIENT_TOKEN", "different")
    monkeypatch.setattr("reme_app.services.cli.locate", lambda *_: {"service": {"token_env": "APPLICATION_TOKEN"}})
    mock_http(monkeypatch, reply)
    await cli(Client, ["query", "--url", "http://explicit"])


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        {"name": "read"},
        {"name": "read", "full_name": "other.write"},
        {"name": "read", "full_name": "../bad.read"},
    ],
)
async def test_invalid_help_target_does_not_consume_stdin(monkeypatch, answer):
    import io

    source = io.StringIO("private")
    monkeypatch.setattr(sys, "stdin", source)

    def reply(request):
        assert request.url.path == "/jobs/help"
        assert json.loads(request.content) == {"name": "read"}
        return httpx.Response(200, json={"success": True, "answer": answer})

    mock_http(monkeypatch, reply)
    with pytest.raises(FlowError, match="Cannot identify"):
        await cli(Application, ["read", "--stdin", "text", "--url", "http://example.invalid"])
    assert source.tell() == 0


class TaskArgs(Request):
    value: int


@register("one")
class FirstTask(BaseTask):
    direct = True
    input_model = TaskArgs


@register("scheduled_only")
class ScheduledTask(BaseTask):
    pass


@register("emit_time")
class EmitTime(BaseStep):
    async def execute(self, ctx):
        from datetime import UTC, datetime

        await ctx.emit({"time": datetime(2026, 12, 23, tzinfo=UTC)})
        return "ok"


class Demo(Application):
    backends = (sys.modules[__name__],)


async def test_direct_task_help_lists_only_direct_tasks():
    entries = await cli(Demo, ["task", "help"])
    assert [entry["name"] for entry in entries] == ["one"]
    assert await cli(Demo, ["task", "help", "name=one"]) == entries[0]
    with pytest.raises(FlowError, match="not_found"):
        await cli(Demo, ["task", "help", "name=scheduled_only"])


def test_local_stream_serializes_progress_like_http(monkeypatch, capsys):
    steps = 'jobs.read.steps=[{"backend":"emit_time"}]'
    monkeypatch.setattr(sys, "argv", ["app", "run", steps, "read", "--json", "--stream"])
    run_cli(Demo)
    output = capsys.readouterr()
    assert json.loads(output.err) == {"time": "2026-12-23T00:00:00Z"}
    assert json.loads(output.out)["answer"] == "ok"
