"""Check the bundled presets and the native Job input contract."""

import pytest
from native_cases import invoke

from reme.plugins.file_system.schema.file_system_config import FileLimits


@pytest.mark.parametrize(
    "preset,backend",
    [("default", "codex"), ("default_as", "agentscope"), ("default_cc", "claude_code")],
)
def test_agent_presets_share_context_and_select_one_backend(make_app, monkeypatch, preset, backend):
    for name in ("LLM", "CC_LLM"):
        monkeypatch.setenv(name + "_API_KEY", "false")
        monkeypatch.setenv(name + "_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("REME_MODEL_EFFORT", "medium")
    monkeypatch.setenv("LLM_MODEL_NAME", "custom")
    groups = make_app(preset).config.components
    wrapper = groups["agent_wrapper"]["default"]
    assert wrapper.backend == backend
    assert wrapper.settings["effort"] == "medium"
    assert bool(groups.get("codex_app_server")) == (backend == "codex")
    assert bool(groups.get("as_llm")) == (backend == "agentscope")
    assert groups["context_agent"] == make_app("default").config.components["context_agent"]
    if backend == "agentscope":
        assert "model" not in wrapper.settings
        model = groups["as_llm"]["default"].settings
        assert model["parameters"]["reasoning_effort"] == "medium"
        credentials = model["credential"]
    else:
        model = wrapper.settings
        credentials = groups["codex_app_server"]["default"].settings if backend == "codex" else model
    assert model["model"] == "custom"
    assert credentials["api_key"] == "false"
    assert credentials["base_url"] == "http://localhost/v1"


def test_agent_context_budgets(make_app, monkeypatch):
    monkeypatch.delenv("REME_MODEL_EFFORT", raising=False)

    def components(preset):
        return {
            kind: {name: binding.settings for name, binding in group.items()}
            for kind, group in make_app(preset).config.components.items()
        }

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


async def test_agent_defaults_bind_the_shared_components(make_app):
    async with make_app("default_as") as app:
        components = {
            kind: {key: await app.component(kind, key) for key in app.component_names(kind)}
            for kind in app.config.components
        }
        wrapper = components["agent_wrapper"]["default"]
        assert wrapper.as_llm is components["as_llm"]["default"]
        roles = {wrapper}
        for name in ("auto_memory", "auto_project", "auto_dream"):
            agent = components["context_agent"][name]
            assert agent.agent_wrapper not in roles
            roles.add(agent.agent_wrapper)
            assert agent.agent_wrapper.as_llm is wrapper.as_llm
            assert agent.agent_wrapper.settings.isolated and not agent.agent_wrapper.native_tools
            assert agent.skill_catalog.file_system is components["file_system"]["default"]
            assert agent.inbox.min_items == (1 if name == "auto_memory" else 5)
            assert agent.inbox.max_wait_seconds == 3600


@pytest.mark.parametrize(
    ("group", "name", "option"),
    [
        ("connector", "local_codex", "enabled"),
        ("keyword_index", "default", "source_dir"),
        ("skill_catalog", "default", "file_sytem"),
        ("as_llm", "default", "max_retrie"),
    ],
)
def test_unknown_component_settings_fail_before_start(make_app, group, name, option):
    with pytest.raises(ValueError, match=option):
        make_app("default_as", components={group: {name: {option: False}}})


def test_unknown_batch_settings_fail_before_start(make_app):
    with pytest.raises(ValueError, match="min_itmes"):
        make_app("default", components={"context_agent": {"auto_memory": {"settings": {"inbox": {"min_itmes": 1}}}}})


@pytest.mark.parametrize("defaults", [{"limti": 1}, {"limit": 0}, {"response": {}}])
def test_invalid_job_defaults_fail_before_start(make_app, defaults):
    with pytest.raises(ValueError, match="default"):
        make_app(jobs={"search": {"defaults": defaults}})


async def test_public_job_defaults_match_execution(make_app):
    jobs = {
        "shell": {"defaults": {"cmd": "echo configured"}},
        "search": {"defaults": {"limit": 1, "query": "findme"}},
    }
    async with make_app(jobs=jobs) as app:
        assert app.job_manager.jobs["search"].schema()["properties"]["limit"]["default"] == 1
        assert app.job_manager.jobs["shell"].schema()["properties"]["cmd"]["default"] == "echo configured"
        assert (await app.call("shell")).answer == "configured\n"
        assert (await invoke(app, "shell", cmd="echo explicit")).answer == "explicit\n"
        assert not (await invoke(app, "shell", cmd="")).success
        for path in ("a.md", "b.md"):
            cmd = f"set -C && echo findme > remefs://global/{path}"
            assert (await invoke(app, "shell", cmd=cmd)).success
        assert (await invoke(app, "search")).answer.count("findme") == 1
        assert (await invoke(app, "search", limit=2)).answer.count("findme") == 2


def test_transfer_overwrite_must_be_selected_by_the_client(make_app):
    with pytest.raises(ValueError, match="upload.*defaults"):
        make_app(jobs={"upload": {"defaults": {"overwrite": True}}})
