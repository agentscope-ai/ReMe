"""The HTTP launch uses the normal YAML, CLI override and environment contracts."""

import pytest

from reme.services import create_service
from reme.config import resolve_app_config
from reme.daemon.launch_management import LaunchManagement
from reme.plugin.manager import Plugin, PluginManager
from reme.schema.launch import LAUNCH_ENV_FIELDS, LaunchArgs


@pytest.mark.parametrize("preset", ["codex", "claude_code"])
def test_launch_preserves_native_configuration(preset, tmp_path):
    """A managed HTTP launch must not derive model or speech settings from the presence of credentials."""
    args = {
        "config": "studio",
        "workspace_dir": str(tmp_path),
        "components": {
            "agent_wrapper": {"default": {"backend": preset, "model": "shared-model"}},
            "codex_app_server": {"default": {"backend": "sdk", "config_overrides": ["custom=true"]}},
        },
        "jobs": {"asr": {"enabled": False}},
    }
    environment = {"LLM_BASE_URL": "https://example.test/v1", "LLM_MODEL_NAME": "shared-model"}
    manager = LaunchManagement({"cli_args": args, "env": {}}, environment, {}, [])
    native = resolve_app_config(log_config=False, _environment=environment, **args)
    assert manager.config == {**native, "environment": environment}
    assert manager.config["components"]["agent_wrapper"]["default"]["model"] == "shared-model"
    assert manager.config["components"]["codex_app_server"]["default"]["config_overrides"] == ["custom=true"]
    snapshot = manager.describe()
    assert snapshot.answer == {"cli_args": args, "env": {}}
    assert set(snapshot.metadata) == {"run_id", "listener", "env_fields"}


def test_secret_references_and_input_validation():
    """Round-trip secret overrides without publishing their values."""
    current = {"LLM_API_KEY": "private"}
    assert LaunchArgs(cli_args={}, env={"LLM_API_KEY": {"keep": True}}).resolve_env(current) == current
    assert not LaunchArgs(cli_args={}, env={}).resolve_env(current)
    for env in (
        {"OTHER": "unknown"},
        {"LLM_API_KEY": {"keep": True}},
        {"LLM_BASE_URL": "https://user:private@remote.test"},
    ):
        with pytest.raises(ValueError):
            LaunchArgs(cli_args={}, env=env).resolve_env({})


def test_plugin_defaults_expand_against_candidate_environment(tmp_path, monkeypatch):
    """Enabling a plugin and supplying its required variable belong to one restart."""
    monkeypatch.delenv("LLM_MODEL_NAME", raising=False)
    plugin = Plugin("example", config={"app_name": "${LLM_MODEL_NAME}"})
    monkeypatch.setattr(PluginManager, "discover", lambda names: PluginManager([plugin] if names else []))
    args = {"config": "default", "workspace_dir": str(tmp_path)}
    manager = LaunchManagement({"cli_args": args, "env": {}}, {}, {}, [])
    candidate = LaunchArgs(cli_args={**args, "plugins": ["example"]}, env={"LLM_MODEL_NAME": "candidate"})
    _, connection, _ = manager.prepare(candidate)
    assert connection["plugins"] == ["example"]


@pytest.mark.parametrize(
    "preset,effort,accepted",
    [("codex", "ultra", True), ("codex", "none", True), ("claude_code", "none", False)],
)
def test_launch_validates_effective_sdk_effort(tmp_path, preset, effort, accepted):
    """Studio and direct launch inputs use the configured wrapper's SDK vocabulary."""
    launch = {
        "cli_args": {
            "config": "default",
            "workspace_dir": str(tmp_path),
            "components": {"agent_wrapper": {"default": {"backend": preset, "effort": effort}}},
        },
        "env": {},
    }
    if accepted:
        assert LaunchManagement(launch, {}, {}, []).config["components"]["agent_wrapper"]["default"]["effort"] == effort
    else:
        with pytest.raises(ValueError, match="Supported claude_code reasoning efforts"):
            LaunchManagement(launch, {}, {}, [])


def test_custom_launch_keeps_local_model_endpoint_and_declared_jobs(tmp_path):
    """Inherited and explicit URLs may point at a LAN service; private URL details stay hidden."""
    config = tmp_path / "custom.yaml"
    config.write_text("service: {backend: http}\njobs: {}\n")
    args = {"cli_args": {"config": str(config)}, "env": {}}
    password = "fixture-url-password"
    manager = LaunchManagement(args, {"LLM_BASE_URL": f"https://user:{password}@remote.test"}, {}, [])
    assert manager.describe().metadata["env_fields"]["LLM_BASE_URL"]["value"] is None
    assert password not in manager.describe().model_dump_json()
    assert manager.config["jobs"] == {}
    config.write_text("service: {backend: http}\nenvironment: {LLM_MODEL_NAME: yaml-default}\n")
    changed, _ = manager.resolve({**args, "env": {"LLM_MODEL_NAME": "explicit"}})
    assert changed["environment"]["LLM_MODEL_NAME"] == "explicit"
    override = {"LLM_BASE_URL": "http://inference.lan:8000/v1"}
    assert LaunchArgs(cli_args={}, env=override).resolve_env({}) == override


def test_cli_arguments_use_the_same_credential_rules_as_config_inspection(monkeypatch):
    """CLI inputs round-trip public URLs and reject credential-bearing URLs and headers."""
    monkeypatch.setitem(LAUNCH_ENV_FIELDS, "CUSTOM_PIN", "secret")
    ordinary = {"components": {"as_llm": {"default": {"credential": {"base_url": "https://llm.test/v1"}}}}}
    assert LaunchArgs(cli_args=ordinary, env={}).cli_args == ordinary
    for args in (
        {"headers": {"X-API-Key": "fixture"}},
        {"components": {"example": {"env": {"CUSTOM_PIN": "fixture"}}}},
        {"mcp_servers": {"example": {"url": "https://fixture@example.test/tool"}}},
        {"mcp_servers": {"example": {"url": "https://example.test/tool?access_token=fixture"}}},
    ):
        with pytest.raises(ValueError, match="credentials|credential-bearing"):
            LaunchArgs(cli_args=args, env={})


@pytest.mark.asyncio
async def test_only_one_restart_can_be_reserved_until_receipt_is_cancelled(tmp_path):
    import asyncio

    from reme import Application
    from reme.schema.launch import LaunchArgs

    args = LaunchArgs(cli_args={"config": "default", "workspace_dir": str(tmp_path)}, env={})
    launch = LaunchManagement(args.model_dump(), {}, {}, [])
    async with Application(**launch.application_config()) as app:
        assert "restart" not in app.context.components
        restart = app.context.jobs["restart_service"]
        assert not restart.enable_serve
        results = await asyncio.gather(
            *(restart(args=args, if_match=launch.run_id, _reserve=launch.reserve) for _ in range(2))
        )
        assert sum(response.success for response in results) == 1
        failure = next(response for response in results if not response.success)
        assert failure.metadata["status_code"] == 409
        launch.cancel("stale-reservation")
        assert launch.pending is not None
        launch.cancel(next(response.answer["run_id"] for response in results if response.success))
        assert (await restart(args=args, if_match=launch.run_id, _reserve=launch.reserve)).success


@pytest.mark.asyncio
async def test_failed_restart_receipt_releases_only_its_reservation(tmp_path):
    from unittest.mock import AsyncMock

    from reme import Application
    from reme.services.http.launch import register_launch_routes
    from reme.schema.launch import LaunchArgs

    args = LaunchArgs(cli_args={"config": "default", "workspace_dir": str(tmp_path)}, env={})
    manager = LaunchManagement(args.model_dump(), {}, {}, [])
    handoff = AsyncMock()
    async with Application(**manager.application_config()) as app:
        service = create_service(app)
        service.build_service(app)
        register_launch_routes(service, manager, handoff)
        endpoint = next(route.endpoint for route in service.api.routes if route.path == "/restart_service")
        receipt = await endpoint(args, manager.run_id)
        assert receipt.status_code == 202
        handoff.assert_not_awaited()
        with pytest.raises(OSError, match="closed"):
            await receipt({"type": "http"}, AsyncMock(), AsyncMock(side_effect=OSError("closed")))
        handoff.assert_not_awaited()
        retry = await endpoint(args, manager.run_id)
        send = AsyncMock()
        await retry({"type": "http"}, AsyncMock(), send)
        assert send.await_args.args[0]["type"] == "http.response.body"
        handoff.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalid_listener_is_rejected_before_restart_handoff(tmp_path):
    """The serving worker must stay available after every rejected restart."""
    from unittest.mock import AsyncMock

    import httpx

    from reme.daemon.worker import managed_server

    args = {"config": "default", "workspace_dir": str(tmp_path), "log_to_file": False}
    manager = LaunchManagement({"cli_args": args, "env": {}}, {}, {}, [])
    handoff = AsyncMock()
    api = managed_server(manager, "", handoff).config.app
    async with (
        api.router.lifespan_context(api),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://127.0.0.1") as client,
    ):
        for options in (
            {"jobs": ["missing"]},
            {"jobs": ["reconcile_indexes"]},
            {"host": "0.0.0.0"},
            {"mcp_path": "/version"},
            {"mcp_path": "/invalid/"},
            {"mcp_path": None},
            {"transport": "stdio"},
            {"public_origins": ["https://example.org/path"]},
        ):
            candidate = {"cli_args": {**args, "service": options}, "env": {}}
            response = await client.post("/restart_service", json=candidate)
            assert response.status_code in (400, 422), options
            assert manager.pending is None
        handoff.assert_not_awaited()
        assert (await client.post("/version", json={})).json()["success"]
        response = await client.post("/restart_service", json={"cli_args": args, "env": {}})
        assert response.status_code == 202
        handoff.assert_awaited_once()


def test_network_restart_uses_the_workers_authentication_without_forwarding_it(tmp_path):
    args = {"config": "default", "workspace_dir": str(tmp_path), "service": {"host": "0.0.0.0"}}
    launch = {"cli_args": args, "env": {}}
    inputs = {"launch": launch, "token": "fixture-token", "run_id": "initial", "sources": {}, "dotenv": []}
    manager = LaunchManagement.from_worker(inputs, {})
    _, connection, _ = manager.prepare(LaunchArgs.model_validate(launch))
    assert connection["service"]["host"] == "0.0.0.0"
    assert inputs["token"] not in manager.describe().model_dump_json()
    assert "REME_API_TOKEN" not in manager.config["environment"]
