import logging
import os
import sqlite3
import time
from contextlib import closing

import psutil
import pytest

from reme.app import Application, FlowError
from reme.app.components.daemon_client import BaseDaemonClient
from reme.app.core import Caller
from reme.app.daemon import ServiceManager, Supervisor, TaskManager
from reme.app.daemon.channel import LIMIT, encode
from reme.app.daemon.pages import bounded_page
from reme.app.daemon.storage import Store
from reme.app.schema import ManageServiceRequest, ManageTaskRequest


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = Supervisor(Application, {"workspace": {"root": str(tmp_path)}})
    with closing(Store(tmp_path / "state.db")) as store:
        server.store = store
        server.tasks = TaskManager(server)
        server.service = ServiceManager(server)
        yield server.tasks


def test_recovery_does_not_duplicate_unverified_processes(manager):
    process = psutil.Process()
    record = {"owner": "owner", "state": "starting", "name": "test"}
    manager.store.insert(dict(record, task_id="pre_start"), {}, False)
    live = dict(record, state="running", pid=os.getpid(), created=process.create_time())
    manager.store.insert(dict(live, task_id="live"), {}, False)
    manager.store.insert(dict(live, task_id="reused", created=0), {}, False)
    manager.recover()
    assert manager.store.get("pre_start")["state"] == "lost"
    assert manager.store.get("reused")["state"] == "lost"
    assert manager.store.get("live")["state"] == "unknown"
    manager.recheck()
    assert manager.unverified == {"live"}
    manager.store.save(manager.store.get("live"), created=0)
    manager.recheck()
    assert manager.store.get("live")["state"] == "lost"
    assert not manager.unverified


def test_pending_survives_reopen_and_ignores_argument_order(manager, tmp_path):
    row = {"task_id": "one", "owner": "alice", "name": "report", "state": "starting"}
    params = {"flags": {"b": True, "a": 1}, "symbols": ["B", "A"]}
    manager.store.insert(row, params, False)
    with closing(Store(tmp_path / "state.db")) as reopened:
        pending = reopened.tasks.pending
        same = {"symbols": ["B", "A"], "flags": {"a": 1, "b": True}}
        assert pending("alice", "report", same)["task_id"] == "one"
        assert pending("bob", "report", same) is None
        assert pending("alice", "other", same) is None
        assert pending("alice", "report", dict(same, symbols=["A", "B"])) is None
        for state in ("starting", "running", "stopping", "unknown"):
            manager.store.save(row, state=state)
            assert pending("alice", "report", same)["state"] == state
        manager.store.save(row, state="lost")
        assert pending("alice", "report", same) is None


def test_cleanup_filters_name_before_limit(manager, monkeypatch):
    caller = Caller("user")
    start = time.time()
    for i, (owner, name) in enumerate((("user", "other"), ("second", "visible"), ("user", "visible"))):
        row = {"task_id": str(i), "owner": owner, "name": name, "state": "running"}
        manager.store.insert(row, {}, False)
        monkeypatch.setattr(time, "time", lambda now=start + i: now)
        manager.store.save(row, state="succeeded")
    monkeypatch.setattr(time, "time", lambda: start + 3 * 86400)
    req = {"action": "cleanup", "name": "visible", "limit": 1, "retention_days": 1}
    assert manager.manage(ManageTaskRequest.validate(req), caller)["candidates"] == ["1"]
    assert manager.manage(ManageTaskRequest.validate({**req, "dry_run": False}), caller)["deleted"] == ["1"]
    assert [r["task_id"] for r in manager.store.rows()] == ["0", "2"]
    with pytest.raises(FlowError, match="not_found"):
        manager.manage(ManageTaskRequest.validate({"action": "get", "task_id": "1"}), caller)


def test_large_page_keeps_valid_cursor():
    rows = ["x" * (LIMIT // 3)] * 4
    first = bounded_page(rows, ManageTaskRequest.validate({"action": "list"}))
    assert len(encode({"answer": first})) <= LIMIT
    assert first["next_cursor"] == "2"
    second = bounded_page(rows, ManageTaskRequest.validate({"action": "list", "cursor": first["next_cursor"]}))
    assert second["next_cursor"] is None
    assert first["items"] + second["items"] == rows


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
    assert daemon.plan.config.workspace.root == str(tmp_path / "custom")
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


def test_paging_survives_insert_delete_and_filters_task_name(manager, monkeypatch):
    from reme.app.daemon import storage

    def add(tid, owner="reader", name="counter", size=20):
        row = {"task_id": tid, "owner": owner, "name": name, "state": "running"}
        manager.store.insert(row, {}, False)
        manager.store.save(row, state="succeeded", result="a" * size)

    add("old")
    add("second")
    add("hidden", name="other")
    add("first")
    add("unrelated", owner="another_schedule", name="other")
    caller = Caller("admin")

    def call(action="list", **params):
        return manager.manage(ManageTaskRequest.validate(dict(action=action, name="counter", **params)), caller)

    first = call(limit=1)
    assert first["items"][0]["task_id"] == "first"
    assert first["next_cursor"].startswith("task-")
    add("new")
    second = call(limit=1, cursor=first["next_cursor"])
    assert second["items"][0]["task_id"] == "second"
    manager.delete("second")
    last = call(limit=1, cursor=second["next_cursor"])
    assert last["items"][0]["task_id"] == "old"
    assert last["next_cursor"] is None
    assert not call(state="failed")["items"]
    with pytest.raises(FlowError, match="cursor"):
        call(cursor="task-no")
    add("big1", size=LIMIT // 2)
    add("big2", size=LIMIT // 2)
    large = call()
    assert len(large["items"]) == 1
    assert call(cursor=large["next_cursor"])["items"][0]["task_id"] == "big1"

    def fail(*args):
        pytest.fail("stats must not read JSON payloads")

    monkeypatch.setattr(storage.json, "loads", fail)
    assert call("stats")["states"] == {"succeeded": 5}
    assert manager.summary()["running"] == 0


def test_unversioned_store_is_left_untouched(tmp_path):
    path = tmp_path / "previous.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("CREATE TABLE tasks(id TEXT PRIMARY KEY); INSERT INTO tasks VALUES ('a');")
        with pytest.raises(ValueError, match="unsupported state schema"):
            Store(path)
        assert db.execute("SELECT * FROM tasks").fetchall() == [("a",)]


async def test_log_severity_and_task_truncation(manager, caplog):
    import asyncio

    from reme.app.daemon import ServiceManager
    from reme.app.daemon.pages import log_page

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
    manager.server.config = manager.server.config.model_copy(
        update={"logging": manager.server.config.logging.model_copy(update={"max_file_mb": 1})}
    )
    stream = asyncio.StreamReader()
    stream.feed_data(b"x" * 1024**2 + b"latest\n")
    stream.feed_eof()
    await manager.capture_log(stream, path)
    req = ManageTaskRequest.validate({"action": "logs", "task_id": "job"})
    assert log_page(path, req) == {"items": ["latest"], "next_cursor": None, "truncated": True}


async def test_management_steps_borrow_the_same_daemon_client(tmp_path):
    class Probe(BaseDaemonClient):
        async def _send(self, op, **data):
            return {"operation": op, "action": data["request"]["action"]}

    async with Probe() as client:
        async with Application(daemon_client=client, workspace={"root": str(tmp_path)}) as app:
            for op, action in (("task", "types"), ("service", "status")):
                result = await app.call(f"manage_{op}", action=action)
                assert result.success and result.answer == {"operation": op, "action": action}
        assert client.is_started


async def test_retention_protects_results_until_acknowledged(manager, monkeypatch, tmp_path):
    class InProcessDaemonClient(BaseDaemonClient):
        async def _send(self, op, **data):
            return await manager.server.dispatch(dict(op=op, **data), False)

    row = {"task_id": "ack", "owner": "owner", "name": "task", "state": "running"}
    manager.store.insert(row, {}, True)
    client = InProcessDaemonClient()
    caller = Caller("owner")
    with pytest.raises(FlowError, match="not_found"):
        await client.acknowledge("ack", caller=caller)
    manager.store.save(row, state="succeeded")
    with pytest.raises(FlowError, match="protected_task"):
        manager.delete("ack")
    future = time.time() + 10 * 86400
    monkeypatch.setattr(time, "time", lambda: future)
    assert not manager.store.candidates(7, 5)
    assert await client.acknowledge("ack", caller=caller)
    with closing(Store(tmp_path / "state.db")) as reopened:
        assert reopened.tasks.get("ack")["state"] == "succeeded"
        assert reopened.tasks.candidates(7, 5) == ["ack"]
    manager.delete("ack")
    with pytest.raises(FlowError, match="not_found"):
        manager.store.get("ack")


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


def test_maintenance_persists_only_changes(manager):
    service = ServiceManager(manager.server)
    service.wid = "current"
    db = service.store.db
    for action, expected in (("drain", True), ("resume", False)):
        req = ManageServiceRequest.validate({"action": action, "expected_worker_id": service.wid})
        before = db.total_changes
        assert service.manage(req)["drained"] is expected
        assert service.manage(req)["drained"] is expected
        assert db.total_changes == before + 1
        assert ServiceManager(manager.server).drained is expected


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

    from reme.app.task.client import TaskClient

    client = TaskClient(SimpleNamespace(app=SimpleNamespace(daemon=None)))
    with pytest.raises(FlowError, match="daemon_unavailable"):
        await client.submit("counter", args={})


def test_restart_cannot_widen_the_launch_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UNDECLARED", "private")
    server = Supervisor(Application, {})
    with pytest.raises(FlowError, match="token_env"):
        server.preflight({}, {"service": {"token_env": "UNDECLARED"}})
    assert "UNDECLARED" not in server.editable_env


def test_restart_rejects_oversized_plan_before_worker_replacement(manager, monkeypatch):
    from reme.app.daemon import channel

    plan = manager.server.plan
    monkeypatch.setattr(channel, "LIMIT", len(plan.payload.encode()) + 200)
    with pytest.raises(FlowError, match="too_large"):
        manager.server.preflight({}, {})
    assert manager.server.plan is plan


@pytest.mark.parametrize("source", ["cli", "yaml"])
async def test_spawn_failure_replays_launch_inputs(manager, tmp_path, monkeypatch, source):
    import asyncio
    from unittest.mock import AsyncMock

    server = manager.server
    server.channel.port = 12345
    server.logger = logging.getLogger("recovery-test")
    service = server.service
    service.state = "running"
    service.wid = "original"
    config = tmp_path / "service.yaml"
    config.write_text("service: {port: 8123}")
    server.activate(server.preflight({}, {"config": str(config)}))
    if source == "yaml":
        config.write_text("service: {port: 8124}")
    overrides = {"service": {"port": 8124}} if source == "cli" else {}
    request = ManageServiceRequest.validate({"action": "restart", "cli_args": overrides})
    receipt = service.manage(request, local=True)
    start = service.start
    attempts = []

    async def try_start():
        attempts.append(service.pending[0].config.service.port)
        if len(attempts) == 1:
            await start()
        else:
            server.stopping = True

    monkeypatch.setattr(service, "start", try_start)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=OSError("spawn failed")))
    await asyncio.wait_for(service.monitor(), 3)
    assert attempts == [8124, 8123 if source == "cli" else 8124]
    assert service.restart_status(receipt["restart_id"])["state"] == "failed"


def test_rotating_credentials_keeps_previous_values_private(tmp_path, monkeypatch):
    class Demo(Application):
        launch_env = ("NEXT_LOGIN",)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FIRST_LOGIN", "first")
    monkeypatch.setenv("NEXT_LOGIN", "next")
    server = Supervisor(Demo, {"service": {"token_env": "FIRST_LOGIN"}})
    with closing(Store(tmp_path / "state.db")) as store:
        server.store = store
        server.tasks = TaskManager(server)
        server.service = ServiceManager(server)
        server.activate(server.preflight({}, {"service": {"token_env": "NEXT_LOGIN"}}))
        assert server.describe()["env"] == {"FIRST_LOGIN": {"keep": True}, "NEXT_LOGIN": {"keep": True}}


async def test_task_requires_process_groups(monkeypatch):
    from types import SimpleNamespace

    from reme.app.daemon import task_process

    monkeypatch.setattr(task_process, "os", SimpleNamespace(name="nt"))
    with pytest.raises(FlowError, match="POSIX") as error:
        await task_process.spawn(None, None, {}, None)
    assert error.value.code == "unsupported_platform"
