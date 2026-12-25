"""Check managed restarts at the HTTP acknowledgement and worker boundaries."""

import asyncio
import json
import socket
from unittest.mock import Mock

import pytest

from reme.daemon import supervisor
from reme.daemon.launch_management import LaunchManagement
from reme.daemon.worker import managed_server
from reme.schema.launch import LaunchArgs, LaunchRejected


def _manager(root):
    args = {
        "config": "file_system",
        "workspace_dir": str(root),
        "service": {"mcp_enabled": False},
        "log_to_file": False,
        "enable_logo": False,
    }
    return LaunchManagement({"cli_args": args, "env": {}}, {}, {}, {})


@pytest.mark.asyncio
async def test_preflight_creates_no_files_and_only_one_reservation(tmp_path):
    manager = _manager(tmp_path / "old")
    target = tmp_path / "new"
    args = LaunchArgs(cli_args={**manager.launch["cli_args"], "workspace_dir": str(target)}, env={})
    first = await manager.reserve(args, manager.run_id)
    assert not target.exists()
    with pytest.raises(LaunchRejected) as conflict:
        await manager.reserve(args, manager.run_id)
    assert conflict.value.status_code == 409
    manager.cancel(first["run_id"])
    target.mkdir()
    second = await manager.reserve(args, manager.run_id)
    assert not list(target.iterdir())
    manager.cancel(first["run_id"])
    assert manager.pending[2] == second["run_id"]
    manager.cancel(second["run_id"])


@pytest.mark.asyncio
async def test_handoff_requires_a_delivered_acknowledgement(tmp_path):
    manager = _manager(tmp_path / "workspace")
    events = []

    async def handoff(launch, connection, run_id):
        events.append(("handoff", run_id))

    api = managed_server(manager, "", handoff).config.app
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/restart_service",
        "query_string": b"",
        "headers": [(b"host", b"localhost"), (b"content-type", b"application/json")],
    }

    async def request(mode):
        body = json.dumps(manager.launch).encode()

        async def receive():
            nonlocal body
            if body:
                data, body = body, None
                return {"type": "http.request", "body": data}
            if mode == "disconnect":
                return {"type": "http.disconnect"}
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == "http.response.start":
                assert message["status"] == 202
            else:
                if mode == "broken":
                    raise BrokenPipeError
                events.append(("ack", json.loads(message["body"])["answer"]["run_id"]))

        await api(dict(scope), receive, send)

    async with api.router.lifespan_context(api):
        await request("disconnect")
        assert manager.pending is None and not events
        with pytest.raises(BrokenPipeError):
            await request("broken")
        assert manager.pending is None and not events
        await request("success")
        run_id = manager.pending[2]
        assert events == [("ack", run_id), ("handoff", run_id)]


def test_startup_deadline_and_owner_stop():
    parent, child = socket.socketpair()
    stop, owner = socket.socketpair()
    with parent, child, stop, owner:
        with pytest.raises(TimeoutError):
            supervisor._handoff(parent, stop, timeout=0.01)
        owner.close()
        assert supervisor._handoff(parent, stop, timeout=1) == (False, b"")


def test_recovery_stops_after_one_failure(monkeypatch, capsys):
    original = {"service": {"port": 2333}, "plugins": []}
    candidate = {"cli_args": {}, "env": {"LLM_API_KEY": "private-value"}}
    message = json.dumps([candidate, {"service": {"port": 2444}, "plugins": [], "config": {}}, "next"]).encode()
    run = Mock(side_effect=[(True, message, 0), OSError("private-value"), (False, b"", 3)])
    monkeypatch.setattr(supervisor, "_run_worker", run)
    with pytest.raises(SystemExit) as exit_info:
        supervisor.run_supervised({"config": "file_system"}, original, {}, {})
    assert exit_info.value.code == 3 and run.call_count == 3
    assert run.call_args.args[2] == original
    assert run.call_args.args[3]["config"] == run.call_args_list[0].args[3]["config"]
    assert run.call_args.args[3]["launch"] == {"cli_args": {"config": "file_system"}, "env": {}}
    assert "LLM_API_KEY" not in run.call_args.args[4]
    errors = capsys.readouterr().err
    assert "replacement failed (OSError)" in errors and "recovery failed (exit 3)" in errors
    assert "private-value" not in errors
