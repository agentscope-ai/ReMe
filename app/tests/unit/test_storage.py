import os
import sqlite3
import time
from contextlib import closing

import psutil
import pytest
from reme_app import FlowError
from reme_app.components.daemon_client import BaseDaemonClient
from reme_app.core import Caller
from reme_app.daemon.channel import LIMIT, encode
from reme_app.daemon.pages import bounded_page
from reme_app.daemon.service_manager import ServiceManager
from reme_app.daemon.storage import Store
from reme_app.schema import ManageServiceRequest, ManageTaskRequest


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


def test_paging_survives_insert_delete_and_filters_task_name(manager, monkeypatch):
    from reme_app.daemon import storage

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
