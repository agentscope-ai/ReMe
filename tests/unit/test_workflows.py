"""Exercise the shared configuration, scheduler and Job lifecycle through public Jobs."""

import pytest

from reme.config import parse_action, parse_kwargs, resolve_app_config
from reme.config.start import connection_config
from reme.core.job_scope import service_tool_scope, visible_jobs
from reme.daemon.launch_management import LaunchManagement
from reme.schema.application_config import JobConfig
from reme.schema.shell import FileLimits
from reme.services.cli.local import _local_job


@pytest.mark.parametrize(
    "options",
    [
        {"exposure": "internal"},
        {"defaults": {"_allowed_path": ["global"]}},
        {"defaults": {"_context_agent": "demo"}},
        {"allowed_paths": [""]},
        {"backend": "cron", "close_timout": 5},
        {"backend": "background", "expose": True},
        {"expose": "false"},
        {"enabled": "false"},
        {"init_steps": [{"backend": "setup"}]},
    ],
)
def test_invalid_job_configuration(options):
    with pytest.raises(
        ValueError, match="Unknown .* Job setting|expose|enabled|init_steps|Reserved Job defaults|allowed_paths"
    ):
        JobConfig(**options)


@pytest.mark.parametrize(
    ("preset", "backend"),
    [("default", "codex"), ("default_as", "agentscope"), ("default_cc", "claude_code")],
)
def test_agent_presets_share_context_and_select_one_backend(preset, backend):
    env = {
        "LLM_API_KEY": "false",
        "LLM_BASE_URL": "http://localhost/v1",
        "CC_LLM_API_KEY": "true",
        "CC_LLM_BASE_URL": "http://localhost/anthropic",
    }
    settings = resolve_app_config(config=preset, _environment=env, log_config=False)
    defaults = resolve_app_config(_environment=env, log_config=False)
    groups = settings["components"]
    wrapper = groups["agent_wrapper"]["default"]
    assert wrapper["backend"] == backend
    assert wrapper["effort"] == "xhigh"
    assert ("codex_app_server" in groups) == (backend == "codex")
    assert ("as_llm" in groups) == (backend == "agentscope")
    assert groups["context_agent"] == defaults["components"]["context_agent"]
    assert settings["jobs"] == defaults["jobs"]

    model = groups["as_llm"]["default"] if backend == "agentscope" else wrapper
    assert model["model"] == "qwen4-35b-a3b"
    if backend == "codex":
        credentials = groups["codex_app_server"]["default"]
    elif backend == "agentscope":
        credentials = model["credential"]
        assert "model" not in wrapper
    else:
        credentials = wrapper
    prefix = "CC_LLM_" if backend == "claude_code" else "LLM_"
    assert credentials["api_key"] == env[prefix + "API_KEY"]
    assert credentials["base_url"] == env[prefix + "BASE_URL"]

    custom = resolve_app_config(
        config=preset, _environment={"LLM_MODEL_NAME": "custom", "REME_MODEL_EFFORT": "medium"}, log_config=False
    )["components"]
    group = "as_llm" if backend == "agentscope" else "agent_wrapper"
    assert custom[group]["default"]["model"] == "custom"
    assert custom["agent_wrapper"]["default"]["effort"] == "medium"
    if backend == "codex":
        entry = custom["codex_app_server"]["default"]["model_catalog"]["models"][0]
        assert entry["slug"] == "custom" and entry["default_reasoning_level"] == "medium"
    if backend == "agentscope":
        assert custom["as_llm"]["default"]["parameters"]["reasoning_effort"] == "medium"


def test_agent_context_budgets():
    def components(preset):
        return resolve_app_config(config=preset, _environment={}, log_config=False)["components"]

    codex = components("default")["codex_app_server"]["default"]
    entry = codex["model_catalog"]["models"][0]
    assert entry["context_window"] == entry["max_context_window"] == 983616
    assert entry["effective_context_window_percent"] == 95
    assert entry["truncation_policy"] == {"mode": "bytes", "limit": FileLimits().display_bytes}
    assert "model_context_window=983616" in codex["config_overrides"]
    assert "model_auto_compact_token_limit=600000" in codex["config_overrides"]
    assert 'model_auto_compact_token_limit_scope="total"' in codex["config_overrides"]

    agent_scope = components("default_as")
    model = agent_scope["as_llm"]["default"]
    assert model["context_size"] == 983616
    assert model["parameters"]["thinking_enable"] is True
    assert model["parameters"]["reasoning_effort"] == "xhigh"
    context = agent_scope["agent_wrapper"]["default"]["context_config"]
    assert context["trigger_ratio"] == 0.6 and context["reserve_ratio"] == 0.1

    claude = components("default_cc")["agent_wrapper"]["default"]["env"]
    assert claude["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "983616"
    assert claude["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "633000"


@pytest.mark.parametrize(
    "options",
    [{"host": ""}, {"host": "a b"}, {"port": True}, {"port": 0}, {"port": 65536}, {"port": 2333.0}],
)
@pytest.mark.parametrize("backend", ["http", "mcp"])
def test_invalid_listener_rejected_before_launch(backend, options):
    from reme.schema import ServiceConfig

    with pytest.raises(ValueError):
        ServiceConfig(backend=backend, **options)


def test_worker_preparation_does_not_start_resources(tmp_path, make_app):
    from reme.config.loader import _MANAGED_CONFIG

    assert "restart_service" not in make_app().context.jobs
    with pytest.raises(FileNotFoundError):
        resolve_app_config(config="_managed", log_config=False)
    with pytest.raises(ValueError, match="supervised workers"):
        resolve_app_config(config=str(_MANAGED_CONFIG), log_config=False)
    root = tmp_path / "cold"
    args = {"config": "file_system", "workspace_dir": str(root), "service": {"port": "29001"}}
    manager = LaunchManagement({"cli_args": args, "env": {}}, {}, {}, {})
    assert not root.exists()
    assert manager.listener["port"] == 29001
    assert manager.app.context.jobs["restart_service"].expose
    assert "restart_service" in visible_jobs(manager.app.context, allow_streams=False)


def test_job_visibility_and_nested_scopes(make_app):
    app = make_app(
        jobs={
            "version": {"expose": False},
            "events": {"backend": "stream"},
            "poll": {"backend": "cron", "cron": "* * * * *", "expose": True},
            "private_poll": {"backend": "cron", "cron": "* * * * *"},
            "worker": {"backend": "background"},
        },
    )
    exposed = set(visible_jobs(app.context))
    tools = set(visible_jobs(app.context, allow_streams=False))
    assert {"help", "poll", "events"} <= exposed
    assert {"help", "poll"} <= tools
    assert "events" not in tools
    assert {"version", "private_poll", "worker"}.isdisjoint(exposed)
    with service_tool_scope(["search", "list_tags"]), service_tool_scope(["list_tags", "version"]):
        assert list(visible_jobs(app.context)) == ["list_tags"]


@pytest.mark.asyncio
async def test_only_tracked_jobs_start_history_records(make_app):
    from unittest.mock import patch

    app = make_app(jobs={"version": {"track_execution": True}})
    history = app.context.history
    async with app:
        with patch.object(history, "start_job_execution", wraps=history.start_job_execution) as start:
            await app.run_job("health_check")
            start.assert_not_called()
            await app.run_job("version")
            start.assert_called_once_with("version")
    assert history.get_job_status("health_check")["health_check"] == []
    assert history.get_job_status("version")["version"][0]["status"] == "succeeded"


def test_out_of_order_history(make_app):
    history = make_app(job_history_limit=1).context.history
    old, new = (history.start_job_execution("version") for _ in range(2))
    history.finish_job_execution("version", new, "succeeded")
    assert len(history.get_job_status("version")["version"]) == 2
    history.finish_job_execution("version", old, "succeeded")
    assert [row["id"] for row in history.get_job_status("version")["version"]] == [new.id]


def test_plugin_import_cannot_modify_builtins(tmp_path):
    from reme.core.registry import R
    from reme.plugin.validation import validate_local

    (tmp_path / "pyproject.toml").write_text('[project.entry-points."reme.plugins"]\ndemo = "global_plugin"\n')
    package = tmp_path / "global_plugin"
    package.mkdir()
    (package / "plugin.yaml").write_text("backends:\n  demo: global_plugin:Demo\n")
    (package / "__init__.py").write_text(
        "from reme.core.registry import R\n"
        "from reme.steps import BaseStep\n"
        "@R.register('undeclared')\n"
        "class Demo(BaseStep): pass\n"
    )
    with pytest.raises(RuntimeError, match="frozen"):
        validate_local(tmp_path)
    assert R.get("step", "undeclared") is None


def test_registry_requires_named_backends_and_isolates_applications():
    from reme.core.registry import R, create_application_registry
    from reme.steps import BaseStep

    registry = create_application_registry()
    with pytest.raises(TypeError, match="name"):
        registry.register(BaseStep)
    assert registry.register("test_step")(BaseStep) is BaseStep
    assert registry.get("step", "test_step") is BaseStep
    assert create_application_registry().get("step", "test_step") is None
    copied = registry.copy()
    with pytest.raises(ValueError, match="test_step.*another_plugin"):
        copied.add("test_step", BaseStep, owner="another_plugin")
    copied.add("private_step", BaseStep, owner="another_plugin")
    assert registry.get("step", "private_step") is None
    with pytest.raises(RuntimeError, match="frozen"):
        R.register("test_step")(BaseStep)


@pytest.mark.asyncio
async def test_job_owns_input_and_each_step_is_fresh(make_app, monkeypatch):
    from reme.plugin import Backend, Plugin, PluginManager
    from reme.steps import BaseStep

    instances = []

    class Echo(BaseStep):
        async def execute(self):
            instances.append(self)
            self.context["history"].append(self.context["text"])
            self.kwargs["options"]["labels"].append(self.kwargs["label"])
            self.context.response.answer = (self.kwargs["label"], self.context["text"])

    plugin = Plugin("workflow", backends=(Backend("echo_test", Echo),))
    monkeypatch.setattr(PluginManager, "discover", lambda names: PluginManager([plugin]))
    step = {"backend": "echo_test", "label": "custom", "options": {"labels": []}}
    job = {"steps": [step], "defaults": {"text": "default", "history": []}}
    app = make_app(plugins=["workflow"], jobs={"echo": job})
    async with app:
        first = await app.run_job("echo")
        second = await app.run_job("echo", text="hello", extra=True)
        assert first.answer == ("custom", "default")
        assert second.answer == ("custom", "hello")
        assert instances[0] is not instances[1]
        assert [step.context["history"] for step in instances] == [["default"], ["hello"]]
        assert all(step.kwargs["options"]["labels"] == ["custom"] for step in instances)


@pytest.mark.asyncio
async def test_internal_job_is_available_to_application_but_not_local_cli(make_app):
    app = make_app(jobs={"version": {"expose": False}})
    with pytest.raises(ValueError, match="internal"):
        async with _local_job(app, "version"):
            pytest.fail("An internal job must not start through the CLI")
    async with app:
        assert (await app.run_job("version")).success


@pytest.mark.asyncio
async def test_local_version_does_not_start_automatic_jobs(make_app):
    app = make_app("default")
    app.context.schedule_cron = True
    async with _local_job(app, "version") as job:
        assert (await job()).success
        assert app.context.jobs["watch_codex"]._task is None
        assert app.context.jobs["run_auto_memory"]._task is None
    assert app.context.schedule_cron


def test_cli_job_grammar():
    assert parse_action("help") == "help"
    assert parse_kwargs("job=python", "service.port=2444") == {"job": "python", "service": {"port": 2444}}
    for invalid in ("", "-help", "job=python"):
        with pytest.raises(ValueError):
            parse_action(invalid)
    for invalid in ("python", "--job=python", "service..port=2444"):
        with pytest.raises(ValueError):
            parse_kwargs(invalid)


def test_typed_settings_reject_typos_and_allow_plugin_options(make_app):
    from reme.services import create_service

    with pytest.raises(ValueError, match="job_hstory_limit"):
        make_app(job_hstory_limit=0)
    with pytest.raises((ValueError, TypeError), match="mcp_enabld"):
        create_service(make_app(service={"mcp_enabld": False}))
    with pytest.raises(ValueError, match="transprt"):
        create_service(make_app(service={"backend": "mcp", "transprt": "stdio"}))
    assert JobConfig(backend="plugin", custom=True).constructor_options()["custom"] is True


def test_mcp_transports_and_path():
    from reme.components.client.mcp import MCPClient
    from reme.services import MCPService

    client = MCPClient(host="127.0.0.1", port=2323, mcp_path="/tools")
    assert client.transport == MCPService().transport == "streamable-http"
    assert str(client.build_transport().url) == "http://127.0.0.1:2323/tools"
    for owner in (MCPService, MCPClient):
        assert owner(transport="stdio").transport == "stdio"
        with pytest.raises(ValueError, match="Unknown MCP transport"):
            owner(transport="unexpected")


def test_config_paths_follow_the_declaring_file(tmp_path, monkeypatch):
    root = tmp_path / "service"
    profiles = root / "profiles"
    profiles.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    (root / "active.yaml").write_text("extends: [file_system, profiles/custom.yml]\nservice: {port: 2444}\n")
    (profiles / "custom.yml").write_text("extends: local.json\nlanguage: zh\n")
    (profiles / "local.json").write_text('{"service":{"host":"localhost","port":2555}}')

    service = connection_config({"config": "active.yaml"}, get_config_dir=lambda: str(root))
    assert service == {"service": {"backend": "http", "host": "localhost", "port": 2444}}
    config = resolve_app_config(config="service/active.yaml", service={"port": 2666}, log_config=False)
    assert config["service"] == {**service["service"], "port": 2666}
    assert config["language"] == "zh" and "shell" in config["jobs"]

    (profiles / "local.json").write_text('{"extends":"../active.yaml"}')
    with pytest.raises(ValueError, match="Circular config inheritance"):
        resolve_app_config(config="service/active.yaml", log_config=False)


def test_preset_names_and_config_files_are_unambiguous(tmp_path, monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("Resolving a config must not query installed plugins")

    monkeypatch.setattr("importlib.metadata.entry_points", unexpected)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        resolve_app_config(config="file_system.yaml", log_config=False)
    (tmp_path / "file_system.yaml").write_text("language: zh")
    assert resolve_app_config(config="file_system.yaml", log_config=False) == {"language": "zh"}
    assert "shell" in resolve_app_config(config="file_system", log_config=False)["jobs"]
    with pytest.raises(ValueError, match="config name"):
        resolve_app_config(config=None, log_config=False)


@pytest.mark.asyncio
async def test_agent_defaults_bind_the_shared_components(make_app):
    async with make_app("default_as") as app:
        components = app.context.components
        wrapper = components["agent_wrapper"]["default"]
        assert wrapper.as_llm is components["as_llm"]["default"]
        for name in ("auto_memory", "auto-project", "auto-dream"):
            agent = components["context_agent"][name]
            assert agent.agent_wrapper is wrapper
            assert agent.skill_catalog.file_system is components["file_system"]["default"]
            assert agent.inbox.min_items == (1 if name == "auto_memory" else 5)
            assert agent.inbox.max_wait_seconds == 3600


@pytest.mark.parametrize(
    ("group", "name", "option"),
    [
        ("connector", "local_codex", "enabled"),
        ("inbox", "auto_memory", "min_itmes"),
        ("keyword_index", "default", "source_dir"),
        ("skill_catalog", "default", "file_sytem"),
        ("as_llm", "default", "max_retrie"),
    ],
)
def test_unknown_component_settings_fail_before_start(make_app, group, name, option):
    with pytest.raises(TypeError, match=option):
        make_app("default_as", components={group: {name: {option: False}}})


def test_service_token_is_only_supplied_at_runtime(make_app, monkeypatch):
    from reme.schema import ServiceConfig
    from reme.services import create_service

    with pytest.raises(ValueError, match="api_token") as error:
        ServiceConfig.model_validate({"api_token": "private-value"})
    assert "private-value" not in str(error.value)
    with pytest.raises(ValueError, match="api_token"):
        make_app(service={"api_token": "unused"})
    monkeypatch.setenv("REME_API_TOKEN", "from-environment")
    assert create_service(make_app()).api_token == "from-environment"


def test_job_names_do_not_include_the_tool_prefix(make_app):
    from reme.core.job_scope import tool_name

    assert tool_name("version") == "reme_version"
    with pytest.raises(ValueError, match="reme_"):
        tool_name("reme_version")
    with pytest.raises(ValueError, match="reme_"):
        make_app(jobs={"reme_example": {}})


@pytest.mark.parametrize("defaults", [{"limti": 1}, {"limit": 0}, {"response": {}}])
def test_invalid_job_defaults_fail_before_start(make_app, defaults):
    with pytest.raises(ValueError, match="default"):
        make_app(jobs={"search": {"defaults": defaults}})


@pytest.mark.asyncio
async def test_public_job_defaults_match_execution(make_app):
    from fastmcp import Client, FastMCP
    from jsonschema import Draft202012Validator

    from reme.services.mcp.tools import add_mcp_job

    jobs = {
        "shell": {"defaults": {"cmd": "echo configured"}},
        "search": {"defaults": {"limit": 1, "query": "findme"}},
    }
    async with make_app(jobs=jobs) as app:
        server = FastMCP("defaults")
        names = set()
        for name in jobs:
            add_mcp_job(
                server,
                app.context.jobs[name],
                registered_names=names,
                injected_job_kwargs={},
                tool_error_on_failure=True,
            )
        async with Client(server) as client:
            tools = {t.name: t.input_schema for t in await client.list_tools()}
            for name in jobs:
                schema = tools[f"reme_{name}"]
                assert (await app.run_job("help", job=name)).metadata["parameters"] == schema
                assert Draft202012Validator(schema).is_valid({})
            assert tools["reme_search"]["properties"]["limit"]["default"] == 1
            assert tools["reme_shell"]["properties"]["cmd"]["default"] == "echo configured"
            assert (await client.call_tool("reme_shell", {})).content[0].text == "configured\n"
        assert (await app.run_job("shell", cmd="echo explicit")).answer == "explicit\n"
        assert not (await app.run_job("shell", cmd="")).success
        for path in ("a.md", "b.md"):
            cmd = f"echo findme | tee --create-only remefs://global/{path}"
            assert (await app.run_job("shell", cmd=cmd)).success
        assert (await app.run_job("search")).answer.count("findme") == 1
        assert (await app.run_job("search", limit=2)).answer.count("findme") == 2


def test_job_schema_cannot_declare_separate_defaults(make_app):
    with pytest.raises(ValueError, match="limit.*defaults"):
        make_app(jobs={"search": {"parameters": {"properties": {"limit": {"default": 1}}}}})


def test_cli_preserves_codex_none_effort(make_app):
    assert parse_kwargs("value=null", "effort=none") == {"value": None, "effort": "none"}
    app = make_app("default", **parse_kwargs("components.agent_wrapper.default.effort=none"))
    wrapper = app.context.components["agent_wrapper"]["default"]
    assert wrapper._turn_options(wrapper.kwargs)["effort"].value == "none"


def test_private_injection_typos_fail_at_configuration(make_app):
    from reme.services import create_service

    options = {"injected_job_kwargs": {"_allowed_path": ["project"]}}
    for backend in ("http", "mcp"):
        with pytest.raises(ValueError, match="_allowed_path"):
            create_service(make_app(service={"backend": backend, **options}))
    with pytest.raises(ValueError, match="_allowed_path"):
        make_app("default", components={"agent_wrapper": {"default": options}})


def test_transfer_overwrite_must_be_selected_by_the_client(make_app):
    with pytest.raises(ValueError, match="upload.*defaults"):
        make_app(jobs={"upload": {"defaults": {"overwrite": True}}})
