import logging

import pytest
from reme_app import Application, FlowError
from reme_app.components.daemon_client import BaseDaemonClient
from reme_app.core import Caller
from reme_app.daemon.service_manager import ServiceManager
from reme_app.daemon.supervisor import Supervisor
from reme_app.schema import ManageServiceRequest, ManageTaskRequest


def test_daemon_uses_default_workspace(tmp_path, monkeypatch):
    package = tmp_path / "sample_workspace_default"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "defaults.yaml").write_text("workspace: {root: custom}\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    class Example(Application):
        app_name = "example"
        defaults = "sample_workspace_default:defaults.yaml"

    daemon = Supervisor(Example, {})
    assert daemon.paths.workspace == Example().paths.workspace == tmp_path / "custom"
    assert daemon.config.workspace.root == str(tmp_path / "custom")
    assert Supervisor(Example, {"workspace": {"root": "explicit"}}).paths.workspace == tmp_path / "explicit"


async def test_management_sees_tasks_across_schedules(manager):
    for owner in ("first", "second"):
        row = {"task_id": owner, "owner": owner, "name": "report", "state": "running"}
        manager.store.insert(row, {"day": 4}, False)
    active = await manager.server.dispatch({"op": "active"}, local=False)
    assert active == [
        {"task_id": name, "name": "report", "status": "running", "owner": name, "args": {"day": 4}}
        for name in ("first", "second")
    ]
    caller = Caller("admin", protocol="http")
    stats = manager.manage(ManageTaskRequest.validate({"action": "stats"}), caller)
    assert stats["states"] == {"running": 2}
    rows = manager.manage(ManageTaskRequest.validate({"action": "list"}), caller)["items"]
    assert {row["task_id"] for row in rows} == {"first", "second"}
    assert all("owner" not in row and "args" not in row for row in rows)
    manager.store.save(manager.store.get("first"), state="succeeded")
    assert await manager.server.dispatch({"op": "active"}, local=False) == active[1:]


async def test_log_severity_and_task_truncation(manager, caplog):
    import asyncio

    from reme_app.daemon.pages import log_page
    from reme_app.daemon.service_manager import ServiceManager

    manager.server.logger = logging.getLogger("worker-test")
    caplog.set_level(logging.WARNING)
    stream = asyncio.StreamReader()
    stream.feed_data(b"INFO:demo:normal\nERR")
    service = ServiceManager(manager.server)
    reader = asyncio.create_task(service.log_output(stream))
    await asyncio.sleep(0)
    stream.feed_data(b"OR:demo:failure\nWARNING:demo:last")
    stream.feed_eof()
    await reader
    assert [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "worker-test"] == [
        ("ERROR", "worker ERROR:demo:failure"),
        ("WARNING", "worker WARNING:demo:last"),
    ]
    path = manager.logs / "job.log"
    server = manager.server
    server.activate(server.preflight(cli_args={**server.current.cli_args, "logging": {"max_file_mb": 1}}))
    stream = asyncio.StreamReader()
    stream.feed_data(b"x" * 1024**2 + b"latest\n")
    stream.feed_eof()
    await manager.capture_log(stream, path)
    req = ManageTaskRequest.validate({"action": "logs", "task_id": "job"})
    assert log_page(path, req) == {"items": ["latest"], "next_cursor": None, "truncated": True}


async def test_management_steps_use_the_worker_daemon_client(tmp_path):
    class Probe(BaseDaemonClient):
        async def _send(self, op, **data):
            return {"operation": op, "action": data["request"]["action"]}

    client = Probe()
    with pytest.raises(ValueError, match="daemon_client must already be running"):
        Application(daemon_client=client)

    async with client:
        async with Application(daemon_client=client, workspace={"root": str(tmp_path)}) as app:
            assert app.daemon is client
            assert not app.component_names("daemon_client")
            for op, action in (("task", "types"), ("service", "status")):
                result = await app.call(f"manage_{op}", action=action)
                assert result.success and result.answer == {"operation": op, "action": action}
        assert client.is_started


async def test_only_one_restart_can_be_reserved_at_a_time(manager, monkeypatch):
    server = manager.server
    server.logger = logging.getLogger("restart-test")
    service = ServiceManager(server)
    service.wid = "first"
    service.state = "running"
    from unittest.mock import Mock

    preflight = Mock(wraps=server.preflight)
    monkeypatch.setattr(server, "preflight", preflight)
    request = ManageServiceRequest.validate({"action": "restart"})
    first = service.manage(request)
    rid = first["restart_id"]
    assert first["state"] == "reserved"
    with pytest.raises(FlowError, match="restart_in_progress"):
        service.manage(request)
    service.confirm(rid)
    service.expire(rid)
    assert service.restart_status(rid)["state"] == "restarting"
    with pytest.raises(FlowError, match="restart_in_progress"):
        service.manage(request, local=True)
    assert preflight.call_count == 1

    service.state = "starting"
    replacement = first["worker_id"]
    assert isinstance(replacement, str)
    service.wid = replacement
    service.heartbeat({"summary": {}})
    assert service.restart_status(rid)["state"] == "ready"
    second = service.manage(request)
    assert second["restart_id"] != rid
    assert preflight.call_count == 2
    service.expire(second["restart_id"])
    assert service.restart_status(second["restart_id"])["state"] == "expired"
    assert service.pending is None
    with pytest.raises(FlowError, match="not_found"):
        service.restart_status("missing")


async def test_daemon_stop_rejects_unexpected_parameters(tmp_path):
    server = Supervisor(Application, {"workspace": {"root": str(tmp_path)}})
    with pytest.raises(FlowError, match="invalid_request"):
        await server.dispatch({"op": "local", "request": {"action": "stop", "instance": "other"}}, True)
    assert not server.stopping
    await server.dispatch({"op": "local", "request": {"action": "stop"}}, True)
    assert server.stopping


def test_no_management_action_can_submit_or_retry_tasks():
    from pydantic import ValidationError

    for op in ("submit", "retry", "rerun"):
        with pytest.raises(ValidationError):
            ManageTaskRequest.validate({"action": op, "name": "counter"})


async def test_submission_without_a_daemon_fails_before_execution():
    from types import SimpleNamespace

    from reme_app.jobs.context import TaskClient

    client = TaskClient(SimpleNamespace(app=SimpleNamespace(daemon=None)))
    with pytest.raises(FlowError, match="daemon_unavailable"):
        await client.submit("counter", args={})


async def test_task_requires_process_groups(monkeypatch):
    from types import SimpleNamespace

    from reme_app.daemon import task_process

    monkeypatch.setattr(task_process, "os", SimpleNamespace(name="nt"))
    with pytest.raises(FlowError, match="POSIX") as error:
        await task_process.spawn(None, None, {}, None)
    assert error.value.code == "unsupported_platform"
