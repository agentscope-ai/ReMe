"""Native ReMe composition, selective imports and server-side authorization."""

import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError

import pytest

from reme import ReMe
from reme.app.core.access.policy import Caller
from reme.core.application import HOST_WARNING
from reme.core.job_scope import tool_limits


def test_builtin_registration_is_independent_of_package_exports(tmp_path):
    from reme.app import Application, Registry, RuntimePlan
    from reme.app.components.daemon_client import LocalDaemonClient
    from reme.app.components.service_client import HttpServiceClient, MCPServiceClient
    from reme.app.steps import system

    # Re-exported classes belong to their defining modules.
    with pytest.raises(ValueError, match="no directly declared"):
        Registry(system)

    config = {
        "components": {"service_client": {"other": {"backend": "http", "settings": {"url": "http://localhost"}}}},
        "jobs": {"timers": {"steps": [{"backend": "schedule_status_step"}]}},
    }
    plan = Application.plan(config, launch=tmp_path)
    for current in (plan, RuntimePlan.restore(Application, plan.payload)):
        assert current.config.jobs["timers"].steps[0]["backend"] == "builtin.schedule_status_step"
        assert current.registry.get("step", "builtin.schedule_status_step") is system.ScheduleStatusStep
        assert current.config.components["service_client"]["other"].backend == "builtin.http"
        assert current.registry.get("daemon_client", "builtin.local") is LocalDaemonClient
        assert current.registry.get("service_client", "builtin.http") is HttpServiceClient
        assert current.registry.get("service_client", "builtin.mcp") is MCPServiceClient


@pytest.mark.parametrize("managed", [False, True])
def test_framework_jobs_without_plugins(tmp_path, managed):
    plan = ReMe.plan({"plugins": []}, managed=managed, launch=tmp_path)
    public = {"version", "help", "health_check"}
    internal = {"manage_jobs", "manage_components", "manage_plugins"}
    supervised = {"manage_task", "manage_service"} if managed else set()
    cfg = plan.config

    assert set(cfg.jobs) == public | internal | supervised
    assert all(job.enabled for job in cfg.jobs.values())
    assert set(plan.explain()["http"]) == set(plan.mcp_tools) == public
    assert ("daemon_client" in cfg.components) is managed
    for name in public | internal:
        assert plan.explain(f"jobs.builtin.{name}.steps")["source"] == "framework"
    for name in supervised:
        assert plan.explain(f"jobs.builtin.{name}.steps")["source"] == "managed"


def test_managed_overrides_do_not_enable_daemon_jobs_locally(tmp_path):
    config = {
        "config": "file_system",
        "jobs": {"builtin.manage_service": {"expose": True}, "builtin.manage_plugins": {"enabled": False}},
    }
    local = ReMe.plan(config, launch=tmp_path).config
    service = ReMe.plan(config, managed=True, launch=tmp_path).config
    assert "manage_service" not in local.jobs
    assert service.jobs["manage_service"].expose
    assert not local.jobs["manage_plugins"].enabled
    assert not service.jobs["manage_plugins"].enabled


@pytest.mark.parametrize(
    "plugins,expected,imports",
    [
        ([], [], []),
        (["file-system"], ["file-system"], []),
        (["context"], ["file-system", "context"], []),
        (["connector-screenshot"], ["file-system", "context", "connector-screenshot"], ["snapshot"]),
        (["connector-harness"], ["file-system", "context", "connector-harness"], ["harness"]),
        (["context-agent"], ["file-system", "context", "context-agent"], ["agent"]),
        (
            ["auto-memory"],
            ["file-system", "context", "context-agent", "connector-harness", "auto-memory"],
            ["agent", "harness"],
        ),
        (
            ["auto-dream"],
            ["file-system", "context", "context-agent", "connector-harness", "auto-dream"],
            ["agent", "harness"],
        ),
        (
            ["auto-project"],
            ["file-system", "context", "context-agent", "connector-harness", "auto-project"],
            ["agent", "harness", "project"],
        ),
    ],
)
def test_fresh_interpreter_selects_only_requested_plugins(tmp_path, plugins, expected, imports):
    script = """
import sys,asyncio,json
from reme import ReMe
from reme.app import builtin
builtin_modules = {f"reme.app.{path}" for path in builtin.backends}
assert len(builtin_modules) == len(builtin.backends)
assert builtin_modules.isdisjoint(sys.modules)
async def run():
    app=ReMe(plugins=json.loads(sys.argv[1]),workspace={"root":sys.argv[2]})
    async with app:
        assert builtin_modules <= sys.modules.keys()
        assert (await app.call("version")).success
        if app.config.plugins == ["file-system"]:
            assert (await app.call("shell", cmd="echo plain > remefs://global/SUMMARY.md")).success
            assert (await app.call("list_context", type="global")).answer["global"]["total"] == 1
            assert not {"reme.schema.context","reme.schema.agent_reply","reme.schema.stream_chunk",
                        "reme.schema.token_usage"}.intersection(sys.modules)
        packages = {m.split(".")[2].replace("_","-") for m in sys.modules if m.startswith("reme.plugins.")}
        assert packages == set(app.config.plugins), (packages, app.config.plugins)
        modules={"agent":"reme.plugins.context_agent","snapshot":"reme.plugins.connector_screenshot.snapshot",
                 "harness":"reme.plugins.connector_harness","project":"reme.plugins.auto_project.agent"}
        selected=[name for name,path in modules.items() if path in sys.modules]
        print(json.dumps([app.config.plugins,selected,list(app.job_manager.jobs)]))
asyncio.run(run())
"""
    output = subprocess.check_output(
        [sys.executable, "-c", script, json.dumps(plugins), str(tmp_path)], text=True, timeout=30
    )
    loaded, modules, jobs = json.loads(output)
    assert loaded == expected
    assert set(modules) == set(imports)
    assert ("shell" in jobs) == bool(plugins)
    assert ("manage_project" in jobs) == ("project" in modules)
    assert ("manage_agent" in jobs) == ("agent" in modules)


async def test_independent_file_index_and_request_boundary(tmp_path, storage):
    async with ReMe(
        config="file_system",
        workspace={"root": str(tmp_path)},
        components={"storage": {"file-system.local": {"backend": storage}}},
    ) as app:
        assert app.config.plugins == ["file-system"]
        assert app.config.service.port == 2333
        path = "remefs://project/one.md"
        assert (await app.call("shell", cmd=f"echo evidence > {path}")).success
        assert (await app.call("reconcile_indexes")).success
        assert path in (await app.call("search", query="evidence")).answer
        for key in ("expected_generation", "session_sources", "_context_agent", "_context_run_id"):
            result = await app.call("shell", cmd=f"echo forged > {path}", **{key: "invalid"})
            assert not result.success and result.metadata["error"]["code"] == "invalid_request"
        token = tool_limits.set({"_context_agent": "auto_memory", "_context_run_id": "stale"})
        try:
            assert not (await app.call("shell", cmd=f"echo stale > {path}")).success
        finally:
            tool_limits.reset(token)
        assert (await app.call("shell", cmd=f"cat {path}")).answer == "evidence\n"


def without_wasi(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("reme.core.application.find_spec", lambda _: None)
    monkeypatch.setattr("reme.core.application.version", missing)


@pytest.mark.parametrize("host,disabled", [(False, False), (False, True), (True, True), (True, False)])
async def test_missing_python_sandbox_obeys_server_authorization(make_app, monkeypatch, caplog, host, disabled):
    without_wasi(monkeypatch)
    jobs = {"python": {"enabled": False}} if disabled else {}
    async with make_app(allow_host_python=host, jobs=jobs) as app:
        active = host and not disabled
        assert app.host_python is active
        assert (HOST_WARNING in caplog.text) == active
        assert (HOST_WARNING in app.job_manager.jobs["shell"].description) == active
        assert ("python" in app.job_manager.public(Caller(protocol="mcp"))) == active
        assert (await app.call("shell", cmd="echo ready > remefs://project/note")).success
        script = "print(reme.cat('remefs://project/note').strip())"
        for job, params in (
            ("python", {"code": script}),
            ("shell", {"cmd": f'python -c "{script}"'}),
            ("shell", {"cmd": f'python3 -c "{script}"'}),
        ):
            result = await app.call(job, **params)
            assert result.success is active, result.metadata
            if active:
                assert result.answer == "ready\n"
        assert not (await app.call("python", code=script, allow_host_python=True)).success


def test_unavailable_and_broken_python_fail_closed(make_app, monkeypatch):
    without_wasi(monkeypatch)
    with pytest.raises(ValueError, match="reme-ai"):
        make_app(jobs={"python": {"enabled": True}})
    monkeypatch.setattr("reme.core.application.version", lambda _: "installed")
    with pytest.raises(ValueError, match="broken"):
        make_app(allow_host_python=True)
    assert not make_app(jobs={"python": {"enabled": False}}, allow_host_python=True).host_python
    monkeypatch.setattr("reme.core.application.find_spec", lambda _: object())
    assert not make_app(allow_host_python=True).host_python


def test_explicit_tools_are_independent_from_exposure(make_app):
    app = make_app("default", jobs={"python": {"enabled": False}, "shell": {"expose": False}})
    agent = app.graph.items["context_agent", "auto_memory"]
    assert "python" in app.config.components["context_agent"]["auto_memory"].settings["job_tools"]
    assert "shell" in agent.job_tools and "python" not in agent.job_tools
    assert "version" not in agent.job_tools
    assert not agent.agent_wrapper._session_options({})["job_tools"]
    for invalid in ("all", ["missing_tool"], None):
        with pytest.raises(ValueError, match="job_tools"):
            make_app("default", components={"agent_wrapper": {"default": {"job_tools": invalid}}})


async def test_management_visibility_and_permissions_are_independent(make_app):
    jobs = {
        "manage_agent": {"steps": [{"backend": "manage_agent_step", "agent_names": ["auto_memory"]}]},
        "manage_project": {"expose": False},
    }
    async with make_app("default", jobs=jobs) as app:
        listing = await app.call("manage_agent", action="list")
        assert [entry["agent_name"] for entry in listing.answer] == ["auto_memory"]
        for name in ("auto-project", "unconfigured"):
            result = await app.call("manage_agent", action="disable", agent_name=name)
            assert not result.success
            assert result.metadata["error"]["code"] == "not_found"
        assert (await app.component("context_agent", "auto-project")).inbox.control.enabled
        for name in ("read_inbox", "reminder_outbox"):
            result = await app.call(name, **({"action": "list"} if name == "reminder_outbox" else {}))
            assert not result.success
            assert result.metadata["error"]["code"] == "forbidden"
        externally_visible = app.job_manager.public(Caller(protocol="http"))
        assert "manage_agent" in externally_visible and "manage_project" not in externally_visible
        assert (await app.call("manage_project", action="bind", project_name="one", paths=["/work"])).success
    async with make_app("default", jobs={"manage_agent": {"expose": False}}) as app:
        externally_visible = app.job_manager.public(Caller(protocol="mcp"))
        assert "manage_agent" not in externally_visible and "manage_project" in externally_visible


def test_remote_transfer_route_uses_only_the_qualified_job_name(tmp_path):
    app = ReMe(plugins=[], workspace={"root": str(tmp_path)}, jobs={"upload": {"steps": [{"backend": "version_step"}]}})
    job = app.job_manager.jobs["upload"]
    assert app.job_manager.full_name(job.name) == "app.upload"
    assert app.mcp_enabled(job.full_name)
    assert ReMe.stdin_field("app.shell", {}) is None
    assert ReMe.stdin_field("file-system.shell", {}) == "cmd"


@pytest.mark.parametrize("preset", ["default", "default_cc"])
@pytest.mark.parametrize("managed", [True, False])
def test_model_preflight_rejects_invalid_effort_before_start_or_restart(monkeypatch, preset, managed):
    monkeypatch.setenv("REME_MODEL_EFFORT", "invalid")
    with pytest.raises(ValueError, match="effort"):
        ReMe.plan({"config": preset}, managed=managed)
    assert ReMe.plan({"config": "file_system"}, managed=managed).config.plugins == ["file-system"]


@pytest.mark.parametrize("field", ["approval_mode", "sandbox", "personality", "session_start_source", "summary"])
def test_codex_rejects_invalid_session_settings_before_start(field):
    components = {"agent_wrapper": {"context-agent.default": {"settings": {field: "invalid"}}}}
    with pytest.raises(ValueError, match=rf"agent_wrapper\.default\.settings\.{field}"):
        ReMe.plan({"plugins": ["context-agent"], "components": components}, managed=True)


async def test_agent_tools_preserve_the_job_owner(tmp_path):
    names = ["context-agent.read_inbox", "file-system.shell", "context-agent.reminder_outbox"]
    jobs = {key: {"steps": [{"backend": "version_step"}]} for key in ("read_inbox", "shell", "upload")}
    async with ReMe(
        plugins=["auto-memory"],
        workspace={"root": str(tmp_path)},
        jobs=jobs,
        components={"context_agent": {"auto-memory.auto_memory": {"settings": {"job_tools": names}}}},
    ) as app:
        agent = await app.component("context_agent", "auto_memory")
        assert [agent.tool(name).full_name for name in names] == names
        assert agent.tool("app.shell") is None
        wrapper = agent.agent_wrapper
        assert wrapper._bound_tools({"job_tools": ["app.upload"]}) == [app.job_manager.jobs["app.upload"]]
        with pytest.raises(ValueError, match="Transfer tool unavailable"):
            wrapper._bound_tools({"job_tools": ["file-system.upload"]})


def test_application_identity_and_outbound_credentials(tmp_path, monkeypatch):
    from reme.app import Application
    from reme.app.components.service_client import ServiceClientSettings

    class CustomApp(Application):
        app_name = "my-app"
        version = "1.2.3"

    plan = CustomApp.plan({}, launch=tmp_path)
    assert plan.paths.workspace == tmp_path / ".my-app"
    assert plan.plugins.group == "my_app.plugins"
    assert plan.config.service.token_env == "MY_APP_TOKEN"
    assert plan.explain()["versions"]["version"] == "1.2.3"
    assert ReMe.plan({"plugins": []}).config.service.token_env == "REME_TOKEN"
    for name in ("bad_name", "A", "my--app", "0app", "a-"):
        with pytest.raises(ValueError, match="app_name"):
            type("Invalid", (Application,), {"app_name": name})

    monkeypatch.setenv("MY_APP_TOKEN", "local")
    monkeypatch.setenv("FLOWLLM_TOKEN", "other")
    target = "http://localhost"
    assert ServiceClientSettings(url=target).token is None
    assert ServiceClientSettings(url=target, token_env="FLOWLLM_TOKEN").token == "other"


@pytest.mark.parametrize(
    "plugin,kind,name,field,value",
    [
        ("connector-screenshot", "resource_store", "screenshots", "ttl_day", 3),
        ("connector-screenshot", "resource_store", "screenshots", "ttl_days", 0),
        ("connector-screenshot", "resource_store", "screenshots", "ttl_days", True),
        ("connector-screenshot", "resource_store", "screenshots", "ttl_days", "3"),
        ("context-agent", "agent_wrapper", "default", "effrot", "high"),
    ],
)
def test_settings_preflight_rejects_invalid_backend_options(plugin, kind, name, field, value):
    config = {"plugins": [plugin], "components": {kind: {f"{plugin}.{name}": {"settings": {field: value}}}}}
    with pytest.raises(ValueError, match=rf"components\.{kind}\.{name}\.settings\.{field}"):
        ReMe.plan(config, managed=True)
