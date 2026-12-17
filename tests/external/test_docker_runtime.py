"""Container configuration and health checks without Docker or model calls."""

import json
import os
from io import BytesIO
from unittest.mock import Mock

import pytest

from reme.components.client.http import HttpClient
from reme.config import parse_kwargs, resolve_app_config
from reme.schema import ApplicationConfig
from scripts import reme_container, test_docker_image


def test_offline_smoke_uses_file_system_without_model_loops():
    """The offline smoke starts the actual shipped configuration without fake Job overrides."""
    config = resolve_app_config(config="file_system", log_config=False)
    jobs = {key: job for key, job in config["jobs"].items() if job.get("enabled", True)}
    assert "service_info" not in config["jobs"]
    assert {"health_check", "version", "search", "shell", "apply_patch"} <= jobs.keys()
    scheduled = {name for name, job in jobs.items() if job["backend"] in {"background", "cron"}}
    assert scheduled == {"refresh_indexes", "reconcile_indexes"}


def test_smoke_checks_the_rendered_health_response(monkeypatch):
    """The HTTP client prints the answer and a separate success indicator."""
    payload = {"success": True, "answer": "healthy", "metadata": {"health": {"healthy": True}}}
    monkeypatch.setattr(test_docker_image, "request", Mock(return_value=(payload, {})))
    display = HttpClient()._format_for_display(json.dumps(payload))
    docker = Mock(side_effect=["", display, "HOST=127.0.0.1 PORT=2432 PID=42"])
    monkeypatch.setattr(test_docker_image, "docker", docker)
    test_docker_image.wait_ready("container", "http://localhost", 2432, "secret")
    assert docker.call_count == 3


def test_smoke_waits_for_the_persisted_note_during_index_rebuild(monkeypatch):
    delay = Mock()
    monkeypatch.setattr(test_docker_image.time, "sleep", delay)
    rebuilding = {"success": False, "metadata": {"error": {"code": "index_rebuilding"}}}
    other = {"success": True, "metadata": {"results": [{"path": "remefs://digest/smoke.md"}]}}
    ready = {"success": True, "metadata": {"results": [{"path": "remefs://daily/smoke.md"}]}}
    request = Mock(side_effect=[(rebuilding, {}), (other, {}), (ready, {})])
    test_docker_image.wait_for_persisted_note(request)
    assert delay.call_count == 2


def test_smoke_rejects_non_transient_search_errors():
    result = {"success": False, "metadata": {"error": {"code": "permission_denied"}}}
    with pytest.raises(AssertionError, match="permission_denied"):
        test_docker_image.wait_for_persisted_note(Mock(return_value=(result, {})))


def test_default_smoke_checks_managed_health_without_studio(monkeypatch):
    health = {"healthy": True, "run_id": "worker-1"}
    request = Mock(
        side_effect=[
            test_docker_image.HTTPError("http://localhost", 401, "Unauthorized", {}, None),
            ({"success": True, "metadata": {"health": health}}, {}),
        ]
    )
    monkeypatch.setattr(test_docker_image, "request", request)
    assert test_docker_image.check_api_access("http://localhost", "secret") == health
    assert request.call_args.args[1:] == ("/health_check", {})


def test_smoke_reads_the_managed_launch_through_service_info(monkeypatch):
    """Probe authentication and then read only the launch fields required by the smoke."""
    launch = {"run_id": "worker-1"}
    request = Mock(
        side_effect=[
            test_docker_image.HTTPError("http://localhost", 401, "Unauthorized", {}, None),
            ({"success": True, "answer": {"launch_config": launch}}, {}),
        ]
    )
    monkeypatch.setattr(test_docker_image, "request", request)
    assert test_docker_image.check_api_access("http://localhost", "secret", studio=True) == launch
    assert request.call_args.args[1:] == ("/service_info", {"fields": ["launch_config"]})
    assert request.call_args.kwargs["headers"] == {"X-ReMe-API-Token": "secret"}


def test_container_defaults_and_cli_override_precedence(tmp_path):
    """CLI overrides win over container settings, including structured service values."""
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"service": {"backend": "http", "port": 8001}, "language": "zh"}))
    command = reme_container.start_command(
        ['service={"port":8003,"web_enabled":false}', "log_to_file=true"],
        {
            "REME_CONFIG": str(config_file),
            "REME_WORKSPACE_DIR": str(tmp_path / "data"),
            "REME_HOST": "0.0.0.0",
            "REME_PORT": "8002",
        },
    )
    config = resolve_app_config(log_config=False, **parse_kwargs(*command[2:]))
    assert config["service"] == {"backend": "http", "host": "0.0.0.0", "port": 8003, "web_enabled": False}
    assert config["workspace_dir"] == str(tmp_path / "data")
    assert config["language"] == "zh"
    assert config["log_to_file"] is True


@pytest.mark.parametrize(
    "config,arguments,expected",
    [
        ({}, [], "Europe/London"),
        ({"timezone": "Asia/Shanghai"}, [], "Asia/Shanghai"),
        ({"timezone": "Asia/Shanghai"}, ["timezone=UTC"], "UTC"),
        ({"timezone": None}, [], None),
    ],
)
def test_container_uses_tz_as_application_default(config, arguments, expected, tmp_path, monkeypatch):
    """Use the shared default without turning TZ into a CLI override."""
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    monkeypatch.setenv("TZ", "Europe/London")
    command = reme_container.start_command(arguments, {"REME_CONFIG": str(config_file), "TZ": "Europe/London"})

    overrides = parse_kwargs(*command[2:])
    assert ("timezone" in overrides) == bool(arguments)
    resolved = resolve_app_config(log_config=False, **overrides)
    assert ApplicationConfig.model_validate(resolved).timezone == expected


def test_container_preserves_file_config_port_and_quoted_paths(tmp_path):
    """Unset environment options preserve the file; paths survive CLI serialization."""
    config_file = tmp_path / 'configuration "with spaces".json'
    config_file.write_text(json.dumps({"service": {"backend": "http", "host": "0.0.0.0", "port": 8234}}))
    command = reme_container.start_command([], {"REME_CONFIG": str(config_file)})
    resolved = resolve_app_config(log_config=False, **parse_kwargs(*command[2:]))
    assert resolved["service"]["port"] == 8234


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"success": True, "metadata": {"health": {"healthy": True}}}, 0),
        ({"success": True, "metadata": {"health": {"healthy": False}}}, 1),
        ({"success": False, "metadata": {"health": {"healthy": True}}}, 1),
        ({"success": True, "metadata": {}}, 1),
        ({"success": True, "metadata": None}, 1),
        (["not a Job response"], 1),
    ],
)
def test_healthcheck_validates_response_body(payload, expected, monkeypatch):
    """HTTP 200 alone cannot turn an unhealthy or malformed response into success."""
    monkeypatch.setenv("REME_API_TOKEN", "probe-token")
    monkeypatch.setattr("reme.daemon.discovery.running_http_workers", lambda: iter([(11, 10, "::", 3456, [])]))
    opener = Mock()
    opener.open.return_value = BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr(reme_container, "build_opener", Mock(return_value=opener))
    assert reme_container.healthcheck() == expected
    request = opener.open.call_args.args[0]
    assert ":3456/health_check" in request.full_url
    assert request.get_method() == "POST"
    assert request.data == b"{}"
    assert request.get_header("X-reme-api-token") == "probe-token"
    assert "X-reme-api-token" not in request.headers


def test_healthcheck_handles_missing_worker(monkeypatch):
    """A stopped worker cannot satisfy the container health check."""
    monkeypatch.setattr("reme.daemon.discovery.running_http_workers", lambda: iter(()))
    assert reme_container.healthcheck() == 1


@pytest.mark.parametrize("action", [["start"], ["--start"], ["reme", "-start"], ["reme", "start"]])
def test_entrypoint_executes_start_and_preserves_cli_action_syntax(action, tmp_path, monkeypatch):
    """All supported start spellings apply defaults and replace the supervisor child."""
    monkeypatch.setattr(reme_container.sys, "argv", ["entrypoint", *action, "service.port=8901"])
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("REME_WORKSPACE_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("REME_TEST_LOADED_AT_START", raising=False)
    monkeypatch.setattr(
        "reme.config.load_env",
        lambda: monkeypatch.setenv("REME_TEST_LOADED_AT_START", "dotenv"),
    )
    exec_command = Mock(side_effect=RuntimeError("exec called"))
    monkeypatch.setattr(reme_container.os, "execvp", exec_command)

    with pytest.raises(RuntimeError, match="exec called"):
        reme_container.main()

    executable, arguments = exec_command.call_args.args
    assert executable == "reme"
    assert arguments[:2] == ["reme", "start"]
    assert parse_kwargs(*arguments[2:])["service"]["port"] == 8901
    assert "REME_TEST_LOADED_AT_START" not in os.environ


def test_entrypoint_passes_other_commands_without_shell_interpolation(tmp_path, monkeypatch):
    """Diagnostic commands retain their literal arguments."""
    command = ["python", "-c", "print('$HOME and `literal text`')"]
    monkeypatch.setattr(reme_container.sys, "argv", ["entrypoint", *command])
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    exec_command = Mock(side_effect=RuntimeError("exec called"))
    monkeypatch.setattr(reme_container.os, "execvp", exec_command)

    with pytest.raises(RuntimeError, match="exec called"):
        reme_container.main()

    exec_command.assert_called_once_with("python", command)


@pytest.mark.parametrize("platform,timezone", [("huggingface", "America/New_York"), ("modelscope", "Asia/Shanghai")])
def test_private_studio_assembles_without_an_instance_token(tmp_path, monkeypatch, platform, timezone):
    """Exercise the hosted template and worker wiring without contacting a provider."""
    from importlib import import_module

    hosted = import_module(f"deploy.{platform}.hosted")
    workspace = tmp_path.resolve()
    if platform == "modelscope":
        monkeypatch.setattr(hosted, "WORKSPACE", workspace)
    inputs = {
        "launch": {"cli_args": {"config": "studio", "workspace_dir": str(workspace)}, "env": {}},
        "token": "",
        "sources": {},
        "dotenv": {},
        "run_id": "test-worker",
    }
    target = ("example/space", "https://example.ms.show", str(workspace))
    server = hosted.private_server(inputs, {}, None, target=target)
    routes = {route.path for route in server.config.app.routes}
    assert {"/service_info", "/list_workspace", "/reme-release", "/restart_service"} <= routes
    assert "/python" not in routes
    config = resolve_app_config(config=str(hosted.HERE / "reme.yaml"), log_config=False)
    assert config["timezone"] == timezone
