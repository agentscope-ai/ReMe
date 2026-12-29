"""ReMe presets select runtime instances independently of backend registration."""

import pytest
from native_cases import collector_config

from reme import ReMe
from reme_app import RuntimePlan


def test_context_registration_alone_adds_no_runtime_work():
    files = ReMe.plan({"plugins": ["file-system"]}).config
    for plan in (ReMe.plan({"plugins": ["context"]}), ReMe.plan({}, overrides={"plugins": ["context"]})):
        cfg = plan.config
        assert cfg.plugins == ["file-system", "context"]
        assert cfg.jobs == files.jobs
        assert cfg.schedules == files.schedules
        assert cfg.components == files.components


def test_direct_task_keeps_the_configured_role_without_service_jobs():
    plan = ReMe.plan({"config": "default"}, task_only=True)
    cfg = RuntimePlan.restore(ReMe, plan.payload).config
    assert not cfg.jobs and not cfg.schedules
    wrapper = cfg.components["context_agent"]["auto_memory"].refs["agent_wrapper"]
    assert "read_inbox" in cfg.components["agent_wrapper"][wrapper].settings["job_tools"]


def test_local_deployment_selects_collectors_without_model_dependencies(tmp_path):
    path = collector_config(tmp_path)
    cfg = ReMe.plan({"config": path}).config
    assert {"agent_wrapper", "context_agent", "inbox"}.isdisjoint(cfg.components)
    assert cfg.jobs["watch_codex"].enabled
    assert cfg.components["connector"]["local_codex"].refs["recipients"] == []
    with pytest.raises(ValueError, match="unknown reference cleanup_resource_step"):
        ReMe.plan({"config": path, "plugins": []})


@pytest.mark.parametrize("preset", ["default", "default_as", "default_cc"])
def test_presets_share_recipients_and_require_opt_in_for_capture(preset):
    plan = ReMe.plan({"config": preset})
    cfg = RuntimePlan.restore(ReMe, plan.payload).config
    assert {name for name, job in cfg.jobs.items() if name.startswith("watch_") and job.enabled} == {
        "watch_codex",
        "watch_claude",
    }
    assert not cfg.jobs["capture_screen"].enabled
    assert cfg.jobs["cleanup_screenshots"].enabled
    assert "recipients" not in cfg.components["connector"]["screenshots"].refs
    roles = ("memory", "dream", "project")
    agents = cfg.components["context_agent"]
    assert "inbox" not in cfg.components
    assert set(agents) == {"remy", "auto_memory", "auto_project", "auto_dream"}
    assert agents["remy"].backend == "remy"
    assert "agent_wrapper" not in agents["remy"].refs
    assert "context_remy" not in cfg.components["agent_wrapper"]
    assert "manage_project" in cfg.jobs
    assert {key for key in cfg.schedules if key.startswith("record_")} == {"record_" + role for role in roles}
    for role in roles:
        name = "auto_" + role
        assert agents[name].backend == role
        schedule = cfg.schedules["record_" + role]
        assert schedule.wake_on == "inbox." + name
        assert cfg.jobs[schedule.job].steps[0]["refs"] == {"context_agent": name}
    for key in ("local_codex", "local_claude", "local_openclaw", "local_hermes"):
        assert cfg.components["connector"][key].refs["recipients"] == ["auto_" + role for role in roles]


@pytest.mark.parametrize(
    ("components", "message"),
    [
        ({"agent_wrapper": {"default": None}}, r"auto_memory.refs.agent_wrapper.*default"),
        ({"agent_wrapper": {"context_auto_memory": {"backend": "codex"}}}, "duplicate components.agent_wrapper"),
        ({"agent_wrapper": {"default": {"settings": None}}}, "settings"),
        ({"context_agent": {"auto_memory": {"refs": None}}}, "refs"),
        ({"context_agent": {"auto_memory": {"refs": {"agent_wrapper": ["default"]}}}}, "one wrapper"),
    ],
)
def test_invalid_agent_bindings_report_configuration_errors(components, message):
    with pytest.raises(ValueError, match=message):
        ReMe.plan({"components": components})


@pytest.mark.parametrize(
    ("skills", "tools", "jobs"),
    [
        (["reme-record"], ["read_inbox"], {}),
        (["custom/review"], ["read_inbox", "shell"], {"shell": {"enabled": False}}),
    ],
)
def test_skills_require_shell_at_configuration_time(skills, tools, jobs):
    settings = {"skills": skills, "job_tools": tools}
    components = {"context_agent": {"auto_memory": {"settings": settings}}}
    with pytest.raises(ValueError, match=r"auto_memory.*skills.*shell.*job_tools"):
        ReMe.plan({"components": components, "jobs": jobs})


def test_agent_without_skills_can_use_read_inbox_alone():
    settings = {"skills": [], "job_tools": ["read_inbox"]}
    components = {"context_agent": {"auto_memory": {"settings": settings}}}
    plan = ReMe.plan({"components": components})
    assert plan.config.components["agent_wrapper"]["context_auto_memory"].settings["job_tools"] == ["read_inbox"]


def test_role_resolves_grants_once_without_changing_template(monkeypatch):
    monkeypatch.setenv("ROLE_TOOL", "shell")
    monkeypatch.setenv("ROLE_ROOT", "remefs://session")
    tools = ["read_inbox", "${ROLE_TOOL}", "shell"]
    limits = {"_allowed_paths": ["${ROLE_ROOT}"]}
    components = {
        "context_agent": {"auto_memory": {"settings": {"job_tools": tools}}},
        "agent_wrapper": {"default": {"settings": {"injected_job_kwargs": limits}}},
    }
    plan = ReMe.plan({"components": components})
    monkeypatch.delenv("ROLE_TOOL")
    monkeypatch.delenv("ROLE_ROOT")
    bindings = RuntimePlan.restore(ReMe, plan.payload).config.components
    assert plan.explain("components.agent_wrapper.context_auto_memory.backend")["source"] == "app.configure"
    role = bindings["agent_wrapper"]["context_auto_memory"].settings
    assert role["job_tools"] == ["read_inbox", "shell"]
    assert bindings["context_agent"]["auto_memory"].settings["job_tools"] == role["job_tools"]
    assert role["injected_job_kwargs"] == {"_allowed_paths": ["remefs://session"]}
    assert "job_tools" not in bindings["agent_wrapper"]["default"].settings


def test_connector_overrides_replace_only_the_selected_source_grant():
    components = {
        "connector": {
            "local_codex": {"refs": {"recipients": ["auto_memory"]}},
            "local_claude": {"refs": {"recipients": []}},
        }
    }
    cfg = ReMe.plan({"config": "default", "components": components}).config
    sources = cfg.components["connector"]
    assert sources["local_codex"].refs["recipients"] == ["auto_memory"]
    assert sources["local_claude"].refs["recipients"] == []
    assert cfg.jobs["watch_claude"].enabled
    assert "inboxes" not in cfg.components["resource_store"]["harness"].refs
    components["connector"]["local_codex"]["refs"]["recipients"] = ["remy"]
    with pytest.raises(ValueError, match=r"local_codex.refs.recipients"):
        ReMe.plan({"config": "default", "components": components})
