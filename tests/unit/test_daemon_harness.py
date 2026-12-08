"""The HTTP launch uses the normal YAML, CLI override and environment contracts."""

import pytest

from reme.components.service.launch_management import LaunchManagement
from reme.config.config_parser import resolve_app_config
from reme.plugin.manager import Plugin, PluginManager
from reme.schema.launch import LAUNCH_ENV_FIELDS, LaunchArgs


@pytest.mark.parametrize("preset", ["proactive", "proactive_cc"])
def test_launch_preserves_native_configuration(preset, tmp_path):
    """A managed HTTP launch must not derive model or speech settings from the presence of credentials."""
    args = {
        "config": preset,
        "workspace_dir": str(tmp_path),
        "components": {"codex_app_server": {"default": {"config_overrides": ["custom=true"]}}},
        "jobs": {"asr": {"enabled": False}},
    }
    environment = {"LLM_BASE_URL": "https://example.test/v1", "REME_MODEL_NAME": "shared-model"}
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
    monkeypatch.delenv("REME_MODEL_NAME", raising=False)
    plugin = Plugin("example", config={"app_name": "${REME_MODEL_NAME}"})
    monkeypatch.setattr(PluginManager, "discover", lambda names: PluginManager([plugin] if names else []))
    args = {"config": "setup", "workspace_dir": str(tmp_path)}
    manager = LaunchManagement({"cli_args": args, "env": {}}, {}, {}, [])
    candidate = LaunchArgs(cli_args={**args, "plugins": ["example"]}, env={"REME_MODEL_NAME": "candidate"})
    manager._prepare(candidate, manager.run_id)  # pylint: disable=protected-access
    _, connection, _ = manager.pending
    assert connection["plugins"] == ["example"]


@pytest.mark.parametrize(
    "preset,effort,accepted",
    [("proactive", "ultra", True), ("proactive", "none", True), ("proactive_cc", "none", False)],
)
def test_launch_validates_effective_sdk_effort(tmp_path, preset, effort, accepted):
    """Studio and direct launch inputs use the configured wrapper's SDK vocabulary."""
    launch = {"cli_args": {"config": preset, "workspace_dir": str(tmp_path)}, "env": {"REME_MODEL_EFFORT": effort}}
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
    config.write_text("service: {backend: http}\nenvironment: {REME_MODEL_NAME: yaml-default}\n")
    changed, _ = manager.resolve({**args, "env": {"REME_MODEL_NAME": "explicit"}})
    assert changed["environment"]["REME_MODEL_NAME"] == "explicit"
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
