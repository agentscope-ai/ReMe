"""Container configuration and health checks without Docker or model calls."""

import json
import os
from unittest.mock import Mock

import httpx
import pytest
from reme import ReMe
from reme_app import FlowError
from reme_app.services.cli import parse
from scripts import reme_container
from tests.docker import smoke_image


def test_offline_smoke_uses_file_system_without_model_loops():
    """The offline smoke starts the actual shipped configuration without fake Job overrides."""
    args = reme_container.start_command([], {})
    config = ReMe.plan(parse(args[2:])).config
    assert config.plugins == ["file-system"]
    assert {"health_check", "version", "search", "shell", "apply_patch", "list_context"} <= config.jobs.keys()
    assert set(config.schedules) == {"refresh_indexes", "reconcile_indexes"}


def test_smoke_checks_the_rendered_health_response(monkeypatch):
    payload = {"success": True, "answer": {"ready": True}}
    monkeypatch.setattr(smoke_image, "request", Mock(return_value=(payload, {})))
    docker = Mock(side_effect=["", json.dumps({"ready": True, "url": "http://127.0.0.1:2432"})])
    monkeypatch.setattr(smoke_image, "docker", docker)
    smoke_image.wait_ready("container", "http://localhost", 2432, "secret")
    assert docker.call_count == 2


def test_smoke_waits_for_the_persisted_note_during_index_rebuild(monkeypatch):
    delay = Mock()
    monkeypatch.setattr(smoke_image.time, "sleep", delay)
    rebuilding = {"success": False, "metadata": {"error": {"code": "index_rebuilding"}}}
    other = {"success": True, "metadata": {"results": [{"path": "remefs://project/other.md"}]}}
    ready = {"success": True, "metadata": {"results": [{"path": "remefs://project/smoke.md"}]}}
    request = Mock(side_effect=[(rebuilding, {}), (other, {}), (ready, {})])
    smoke_image.wait_for_persisted_note(request)
    assert delay.call_count == 2


def test_smoke_rejects_non_transient_search_errors():
    result = {"success": False, "metadata": {"error": {"code": "permission_denied"}}}
    with pytest.raises(AssertionError, match="permission_denied"):
        smoke_image.wait_for_persisted_note(Mock(return_value=(result, {})))


def test_container_defaults_and_cli_override_precedence(tmp_path):
    config = tmp_path / 'config "with spaces".yaml'
    config.write_text("service: {port: 8234}")
    env = {"REME_CONFIG": str(config), "REME_WORKSPACE_DIR": str(tmp_path), "REME_HOST": "0.0.0.0"}

    def plan(args):
        return ReMe.plan(parse(reme_container.start_command(args, env)[2:])).config

    assert plan([]).service.port == 8234
    env["REME_PORT"] = "2444"
    assert plan([]).service.port == 2444
    cfg = plan(["service.port=2300"])
    assert cfg.service.port == 2300 and cfg.service.host == "0.0.0.0"
    assert cfg.workspace.root == str(tmp_path.resolve())


@pytest.mark.parametrize(
    ("status", "ready", "worker", "code"),
    [(200, True, "w", 0), (200, False, "w", 1), (200, True, "stale", 1), (302, True, "w", 1), (503, True, "w", 1)],
)
def test_healthcheck_validates_listener(monkeypatch, status, ready, worker, code):
    monkeypatch.setenv("REME_TOKEN", "test-only")

    async def daemon(*args):
        return {"ready": True, "url": "http://[::1]:2234", "worker_id": "w"}

    monkeypatch.setattr("reme_app.services.cli.daemon", daemon)
    response = httpx.Response(
        status,
        request=httpx.Request("POST", "http://test"),
        json={"success": True, "answer": {"ready": ready, "worker_id": worker}},
    )
    post = Mock(return_value=response)
    monkeypatch.setattr(httpx, "post", post)
    assert reme_container.healthcheck() == code
    post.assert_called_once_with(
        "http://[::1]:2234/jobs/health_check",
        json={},
        headers={"Authorization": "Bearer test-only"},
        timeout=4,
        follow_redirects=False,
        trust_env=False,
    )


def test_healthcheck_handles_missing_worker(monkeypatch):
    async def daemon(*args):
        raise FlowError("daemon_unavailable")

    monkeypatch.setattr("reme_app.services.cli.daemon", daemon)
    assert reme_container.healthcheck() == 1


def run_entrypoint(monkeypatch, tmp_path, command):
    monkeypatch.setattr(reme_container.sys, "argv", ["entrypoint", *command])
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    exec_command = Mock(side_effect=RuntimeError("exec called"))
    monkeypatch.setattr(reme_container.os, "execvp", exec_command)
    with pytest.raises(RuntimeError, match="exec called"):
        reme_container.main()
    exec_command.assert_called_once()
    return exec_command.call_args.args


@pytest.mark.parametrize("action", [["start"], ["reme", "start"]])
def test_entrypoint_executes_start_and_preserves_cli_action_syntax(action, tmp_path, monkeypatch):
    """All supported start spellings apply defaults and replace the supervisor child."""
    monkeypatch.setenv("REME_WORKSPACE_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("REME_TEST_LOADED_AT_START", raising=False)
    executable, arguments = run_entrypoint(monkeypatch, tmp_path, [*action, "service.port=8901"])
    assert executable == "reme"
    assert arguments[:2] == ["reme", "start"]
    assert parse(arguments[2:])["service"]["port"] == 8901
    assert "REME_TEST_LOADED_AT_START" not in os.environ


def test_entrypoint_passes_other_commands_without_shell_interpolation(tmp_path, monkeypatch):
    """Diagnostic commands retain their literal arguments."""
    command = ["python", "-c", "print('$HOME and `literal text`')"]
    assert run_entrypoint(monkeypatch, tmp_path, command) == ("python", command)
