import json
import sys
from functools import partial

import httpx
import pytest
from pydantic import ValidationError, field_validator

from reme.app import Application, BaseTask, FlowError, Request, register
from reme.app.daemon import Supervisor
from reme.app.schema import ManageJobsRequest
from reme.app.services.cli import cli, run_cli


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


@pytest.mark.parametrize("body", [{"detail": "not found"}, {"success": False, "metadata": {"error": {}}}])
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
    from reme.app.config import read_config

    path = tmp_path / "duplicate.yaml"
    path.write_text("service:\n  port: 8080\n  port: 8090\n")
    with pytest.raises(FlowError, match=r"duplicate\.yaml.*line 3"):
        read_config(path)
    path.write_text("service: &base\n  port: 8080\nexample:\n  <<: *base\n  port: 8090\n")
    assert read_config(path)["example"]["port"] == 8090


async def test_management_cursor_round_trip(tmp_path):
    cfg = tmp_path / "app.yaml"
    cfg.write_text("jobs: {builtin.manage_jobs: {expose: true}}")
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
        if request.url.path == "/jobs/builtin.help":
            assert stream.tell() == 0
            if body["name"] == "hidden":
                return httpx.Response(404, json={"success": False, "metadata": {"error": {"code": "not_found"}}})
            return httpx.Response(200, json={"success": True, "answer": {"name": "news.read"}})
        assert body == {"text": "  a\r\nb\n", "host": "host", "port": 43, "url": "input"}
        return httpx.Response(200, json={"success": True, "answer": "ok"})

    monkeypatch.setenv("APPLICATION_URL", "http://environment")
    mock_http(monkeypatch, reply)
    opts = ["--stdin", "text", "--json", "--url", "http://explicit"]
    assert not (await cli(Application, ["hidden", *opts]))["success"]
    assert stream.tell() == 0
    assert (await cli(Application, ["read", *opts, "host=host", "port=43", "url=input"]))["success"]
    assert requests == ["/jobs/builtin.help", "/jobs/builtin.help", "/jobs/news.read"]


@pytest.mark.parametrize("flags", ["expose=false", "enabled=false"])
async def test_job_visibility(flags):
    with pytest.raises(FlowError, match="not_found"):
        await cli(Application, ["run", "jobs.builtin.version." + flags, "version"])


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

    monkeypatch.setattr("reme.app.services.cli.commands.daemon", discover)
    mock_http(monkeypatch, serve)
    monkeypatch.setenv("APPLICATION_URL", "http://environment")
    await cli(Application, ["query"])
    monkeypatch.delenv("APPLICATION_URL")
    await cli(Application, ["query"])
    assert current == ["environment", "instance"]


async def test_concurrent_restart_and_launch_privacy(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from reme.app.daemon.service_manager import ServiceManager
    from reme.app.schema import ManageServiceRequest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPLICATION_TOKEN", "private-test")
    monkeypatch.setenv("OTHER_ENV", "hidden")
    app = Supervisor(Application, {"service": {"host": "127.0.0.1", "port": 12345}})
    app.store = Mock()
    app.service = ServiceManager(app)
    app.service.state = "running"
    app.service.wid = "before"
    req = ManageServiceRequest.validate({"action": "restart", "cli_args": {"service": {"port": 12346}}})
    receipt = app.service.manage(req)
    assert app.describe()["cli_args"] == {"service": {"host": "127.0.0.1", "port": 12345}}
    assert app.describe()["env"] == {"APPLICATION_TOKEN": {"keep": True}}
    assert app.service.pending is not None
    assert app.service.pending[0].config.service.port == 12346
    with pytest.raises(FlowError, match="restart_in_progress"):
        app.service.manage(req)
    app.service.expire(receipt["restart_id"])
    assert app.service.pending is None
    assert app.describe()["worker_id"] == "before"


async def test_daemon_locates_the_launch_workspace(tmp_path, monkeypatch):
    from reme.app.core import Paths
    from reme.app.schema.config import Workspace

    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.yaml").write_text('workspace: {root: "${DEMO_DIR}"}\n')
    (tmp_path / "local.env").write_text("DEMO_DIR=custom\n")
    endpoint = Paths.resolve(Application.app_name, Workspace(root="custom")).socket
    endpoint.parent.mkdir(parents=True)
    endpoint.write_text('{"port": 12345}')

    async def send(endpoint, op, **kwargs):
        return endpoint["port"]

    monkeypatch.setattr("reme.app.daemon.channel.send", send)
    args = ["daemon", "status", "config=app.yaml", "--env-file", "local.env"]
    assert await cli(Application, args) == 12345


async def test_invalid_service_is_rejected_before_a_request(monkeypatch):
    config = {"service": ["invalid"]}
    monkeypatch.setattr("reme.app.services.cli.commands.locate", lambda *_: config)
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
    monkeypatch.setattr(
        "reme.app.services.cli.commands.locate", lambda *_: {"service": {"token_env": "APPLICATION_TOKEN"}}
    )
    mock_http(monkeypatch, reply)
    await cli(Client, ["query", "--url", "http://explicit"])


@pytest.mark.parametrize("answer", [None, {}, {"name": "read"}, {"name": "other.write"}, {"name": "../bad.read"}])
async def test_invalid_help_target_does_not_consume_stdin(monkeypatch, answer):
    import io

    source = io.StringIO("private")
    monkeypatch.setattr(sys, "stdin", source)

    def reply(request):
        assert request.url.path == "/jobs/builtin.help"
        assert json.loads(request.content) == {"name": "read"}
        return httpx.Response(200, json={"success": True, "answer": answer})

    mock_http(monkeypatch, reply)
    with pytest.raises(FlowError, match="fully qualified"):
        await cli(Application, ["read", "--stdin", "text", "--url", "http://example.invalid"])
    assert source.tell() == 0


class TaskArgs(Request):
    value: int


class PositiveArgs(TaskArgs):
    @field_validator("value")
    @classmethod
    def positive(cls, value):
        if value <= 0:
            raise ValueError("must be positive")
        return value


@register("one")
class FirstTask(BaseTask):
    direct = True
    input_model = TaskArgs


@register("two")
class SecondTask(BaseTask):
    direct = True
    input_model = PositiveArgs


@register("scheduled_only")
class ScheduledTask(BaseTask):
    pass


class TaskDemo(Application):
    backends = (sys.modules[__name__],)

    @classmethod
    def task_sequences(cls, registry):
        return {"both": ["one", "two"]}


@pytest.mark.parametrize(
    "name,members", [("one", ["two"]), ("empty", []), ("bad", ["missing"]), ("bad", ["scheduled_only"])]
)
async def test_task_sequence_catalog_rejects_invalid_definitions(monkeypatch, name, members):
    monkeypatch.setattr(TaskDemo, "task_sequences", classmethod(lambda cls, registry: {name: members}))
    for cmd in ("help", name):
        with pytest.raises(ValueError, match=name):
            await cli(TaskDemo, ["task", cmd])


async def test_task_sequence_preflights_every_member_before_launch(monkeypatch):
    calls = []

    async def run_local(cls, plan, name, params, values):
        calls.append(name)
        return name

    monkeypatch.setattr("reme.app.daemon.task_process.run_local", run_local)
    with pytest.raises(FlowError, match="invalid task arguments"):
        await cli(TaskDemo, ["task", "both", "value=0"])
    assert calls == []
    assert await cli(TaskDemo, ["task", "one", "value=0"]) == "one"
    assert calls == ["one"]
    assert await cli(TaskDemo, ["task", "both", "value=1"]) == ["one", "two"]


async def test_task_sequence_help_and_execution_reject_incompatible_inputs(monkeypatch):
    class MoreArgs(TaskArgs):
        extra_input: str

    async def unexpected_launch(*args):
        pytest.fail("A malformed sequence must not start its first task")

    assert (await cli(TaskDemo, ["task", "help", "name=both"]))["tasks"] == ["one", "two"]
    monkeypatch.setattr(SecondTask, "input_model", MoreArgs)
    monkeypatch.setattr("reme.app.daemon.task_process.run_local", unexpected_launch)
    for cmd in ("help", "both"):
        with pytest.raises(ValueError, match="both: tasks must share an input schema"):
            await cli(TaskDemo, ["task", cmd, "value=1"])
