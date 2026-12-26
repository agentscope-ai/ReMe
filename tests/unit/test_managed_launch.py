"""Check managed restarts at the HTTP acknowledgement and worker boundaries."""

import asyncio
import json
import socket
from unittest.mock import AsyncMock, Mock

import pytest

from reme.daemon import supervisor
from reme.daemon.launch_management import LaunchManagement
from reme.daemon.worker import managed_server
from reme.schema.launch import LaunchArgs, LaunchRejected


def _manager(root, **overrides):
    args = {
        "config": "file_system",
        "workspace_dir": str(root),
        "service": {"mcp_enabled": False},
        "log_to_file": False,
        "enable_logo": False,
        **overrides,
    }
    return LaunchManagement({"cli_args": args, "env": {}}, {}, {}, {})


@pytest.mark.parametrize(
    "overrides",
    [
        {"service": {"jobs": []}},
        {"jobs": {"restart_service": {"expose": False}}},
        {"jobs": {"restart_service": {"enabled": False}}},
    ],
)
def test_restart_uses_normal_job_visibility(tmp_path, overrides):
    from reme.core.job_scope import visible_jobs

    manager = _manager(tmp_path / "workspace", **overrides)
    server = managed_server(manager, "", AsyncMock())
    assert "/restart_service" not in server.config.app.openapi()["paths"]
    assert "restart_service" not in visible_jobs(manager.app.context, allow_streams=False)


def test_restart_flags_require_a_worker_and_cannot_replace_the_step(tmp_path):
    from reme.config.prepare import prepare_context

    overrides = {"restart_service": {"expose": True}}
    assert not prepare_context({"jobs": overrides}).app_config.jobs
    with pytest.raises(ValueError, match="reserved"):
        _manager(tmp_path, jobs={"restart_service": {"steps": []}})
    with pytest.raises(ValueError, match="reserved"):
        _manager(tmp_path, jobs={"alias": {"steps": [{"backend": "restart_service_step"}]}})


@pytest.mark.asyncio
async def test_agent_restart_uses_the_managed_job(tmp_path):
    from reme.components.agent.agent_wrapper import CodexAgentWrapper
    from reme.core.job_scope import invoke_tool

    # The agent may only restart, while the replacement must still serve the entire allowlist.
    manager = _manager(tmp_path / "workspace", service={"mcp_enabled": False, "jobs": ["restart_service", "help"]})
    handoff = AsyncMock()
    managed_server(manager, "", handoff)
    wrapper = CodexAgentWrapper(app_context=manager.app.context)
    (job,) = wrapper._resolve_job_tools(["restart_service"])
    args = {**manager.launch, "expected_run_id": manager.run_id}
    for restricted in [{"_allowed_paths": []}, {"_context_agent": "reader"}]:
        denied = await invoke_tool(job, args, restricted, [job.name])
        assert not denied.success and manager.pending is None
    with pytest.raises(ValueError, match="Private"):
        await invoke_tool(job, {**args, "_defer_restart": True}, {}, [job.name])
    receipt = await invoke_tool(job, args, {}, [job.name])
    assert receipt.success and receipt.answer["accepted"]
    handoff.assert_awaited_once()
    assert handoff.await_args.args[2] == receipt.answer["run_id"]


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


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt", [True, False])
async def test_mcp_handoff_requires_the_reserved_receipt(receipt):
    from reme.services.http.launch import RestartHandoff

    controller = Mock(acknowledge=AsyncMock())
    handoff = AsyncMock()

    async def respond(scope, receive, send):
        await send({"type": "http.response.start", "status": 200})
        scope["reme.defer_restart"]("next-worker")
        # Both an MCP failure and a successful reply can end with an empty frame and HTTP 200.
        body = b'data: {"result":{"run_id":"next-worker"}}' if receipt else b'data: {"error":{"code":-32603}}'
        await send({"type": "http.response.body", "body": body, "more_body": True})
        controller.acknowledge.assert_not_awaited()
        await send({"type": "http.response.body", "body": b""})

    scope = {"type": "http", "method": "POST", "path": "/tools"}
    await RestartHandoff(respond, controller, handoff, "/tools")(scope, AsyncMock(), AsyncMock())
    if receipt:
        controller.acknowledge.assert_awaited_once_with("next-worker", handoff)
        controller.cancel.assert_not_called()
    else:
        controller.acknowledge.assert_not_awaited()
        controller.cancel.assert_called_once_with("next-worker")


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
