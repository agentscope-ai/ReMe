"""Public deployment fields must survive the CLI, runtime plans and worker restarts."""

import pytest

from reme import ReMe
from reme_app import FlowError, RuntimePlan
from reme_app.daemon.supervisor import Supervisor
from reme_app.services.cli import cli


async def test_directory_override_reaches_agent_and_summary_reader(tmp_path):
    config = tmp_path / "site.yaml"
    config.write_text("extends: default\nworkspace:\n  session_dir: summaries\ntimezone: UTC\n")
    workspace = {"root": str(tmp_path / "notes"), "session_dir": "daily"}
    plan = ReMe.plan({"config": str(config), "workspace": workspace, "environment": {"EDITOR": "vi"}})
    restored = RuntimePlan.restore(ReMe, plan.payload)
    assert restored.config.timezone == "UTC"
    assert restored.config.environment == {"EDITOR": "vi"}
    assert "app" not in restored.config.model_dump()
    assert restored.config.workspace.session_dir == plan.config.workspace.session_dir == "daily"
    assert (
        restored.config.workspace
        != ReMe.plan(
            {"config": str(config), "workspace": {**workspace, "session_dir": "other"}, "environment": {"EDITOR": "vi"}}
        ).config.workspace
    )
    async with ReMe(runtime_plan=restored) as app:
        agent = await app.component("context_agent", "auto_memory")
        path = agent.memory_dir({"session_key": "codex/demo"})
        assert str(path) == "remefs://daily/codex/demo"
        folder = app.paths.workspace / "daily/codex/demo"
        folder.mkdir(parents=True)
        (folder / "SUMMARY.md").write_text("Hello")
        result = await app.call("list_context", type="session")
        assert result.success, result.answer
        assert result.answer["session"]["items"] == [
            {"harness": "codex", "session_id": "demo", "path": str(path), "summary": "Hello"}
        ]
        assert not (app.paths.workspace / "session").exists()


async def test_cli_and_supervisor_share_workspace_schema(tmp_path):
    args = ['plugins=["file-system"]', f"workspace.root={tmp_path}", "workspace.session_dir=daily", "timezone=UTC"]
    info = await cli(ReMe, ["config", "explain", *args, "--path", "workspace.session_dir"])
    assert info["source"] == "CLI"
    workspace = {"root": str(tmp_path), "session_dir": "daily"}
    server = Supervisor(ReMe, {"plugins": ["file-system"], "workspace": workspace})
    with pytest.raises(FlowError, match="change workspace"):
        server.preflight(cli_args={"plugins": ["file-system"], "workspace": {**workspace, "session_dir": "sessions"}})
    with pytest.raises(ValueError, match="Unknown configuration path"):
        server.current.plan.explain("app.session_dir")


@pytest.mark.parametrize(
    "invalid",
    [
        {"app": {"session_dir": "daily"}},
        {"app": {"allow_host_python": True}},
        {"workspace": {"daily_dir": "daily"}},
        {"workspace": {"session_dir": "../outside"}},
        {"workspace": {"resource_dir": "/tmp/feed"}},
        {"workspace": {"session_dir": "project/private"}},
        {"timezone": "Not/AZone"},
        {"allow_host_python": "true"},
    ],
)
def test_public_settings_reject_misplaced_or_unsafe_values(invalid):
    with pytest.raises(ValueError):
        ReMe.plan({"plugins": ["file-system"], **invalid})


@pytest.mark.parametrize("preset", ["default", "default_as"])
def test_only_project_uses_its_own_model(preset):
    components = {
        "as_llm": {"project_llm": {"backend": "openai", "settings": {"model": "project-model"}}},
        "agent_wrapper": {"project_wrapper": {"backend": "agentscope", "refs": {"as_llm": "project_llm"}}},
        "context_agent": {"auto_project": {"refs": {"agent_wrapper": "project_wrapper"}}},
    }
    plan = ReMe.plan({"config": preset, "components": components})
    bindings = RuntimePlan.restore(ReMe, plan.payload).config.components
    # Each role owns a wrapper, but must retain the dependencies of its selected template.
    for role, template in (("auto_project", "project_wrapper"), ("auto_memory", "default"), ("auto_dream", "default")):
        wrapper = bindings["context_agent"][role].refs["agent_wrapper"]
        assert wrapper == f"context_{role}"
        actual = bindings["agent_wrapper"][f"context_{role}"]
        source = bindings["agent_wrapper"][template]
        assert (actual.backend, actual.refs) == (source.backend, source.refs)
    assert bindings["agent_wrapper"]["context_auto_project"].refs["as_llm"] == "project_llm"
    assert bindings["as_llm"]["project_llm"].settings["model"] == "project-model"


@pytest.mark.parametrize("path", ["tasks", "daemon", "logs", "Logs/a", "daily/daemon"])
def test_notes_cannot_overlap_runtime_state(tmp_path, path):
    workspace = {"root": str(tmp_path), "session_dir": path}
    if path == "daily/daemon":
        workspace["state_root"] = str(tmp_path / "daily")
    with pytest.raises(ValueError, match="overlaps"):
        ReMe.plan({"plugins": ["file-system"], "workspace": workspace})


def test_external_state_does_not_reserve_note_names(tmp_path):
    workspace = {"root": str(tmp_path / "notes"), "state_root": str(tmp_path / "state"), "session_dir": "logs"}
    assert ReMe.plan({"plugins": ["file-system"], "workspace": workspace}).config.workspace.session_dir == "logs"


async def test_local_storage_keeps_nested_runtime_state_private(tmp_path):
    from reme.core.schema.file_path import BackendPath
    from reme.core.schema.file_system_error import FileSystemError

    workspace = {"root": str(tmp_path), "state_root": str(tmp_path / "runtime")}
    async with ReMe(plugins=["file-system"], workspace=workspace) as app:
        storage = (await app.component("file_system")).storage
        root = BackendPath(("runtime",))
        for path in (root.child("logs"), root.child("daemon"), BackendPath(("tasks",))):
            with pytest.raises(FileSystemError) as denied:
                await storage.stat(path)
            assert denied.value.code == "permission_denied"
        with pytest.raises(FileSystemError) as denied:
            await storage.rename(root, BackendPath(("moved",)))
        assert denied.value.code == "permission_denied"


@pytest.mark.parametrize(
    "workspace",
    [
        {"agent_dir": "indexes"},
        {"index_dir": "Agents/active"},
        {"storage_dir": "skills/shared"},
        {"storage_dir": "runtime", "index_dir": "runtime/search"},
        {"agent_dir": "logs/child"},
    ],
)
def test_internal_directories_have_separate_owners(workspace):
    with pytest.raises(ValueError, match="overlaps"):
        ReMe.plan({"plugins": ["file-system"], "workspace": workspace})


async def test_daemon_location_does_not_depend_on_note_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("NOTE_FOLDER", raising=False)
    monkeypatch.setenv("STATE_ROOT", str(tmp_path))
    config = tmp_path / "settings.yaml"
    config.write_text("workspace:\n  state_root: ${STATE_ROOT}\n  instance: demo\n  session_dir: ${NOTE_FOLDER}\n")
    endpoint = tmp_path / "daemon/demo/endpoint.json"
    endpoint.parent.mkdir(parents=True)
    endpoint.write_text('{"port": 12345}')

    async def send(address, source, request):
        assert address == {"port": 12345} and source == "local"
        return request["action"]

    monkeypatch.setattr("reme_app.daemon.channel.send", send)
    for action in ("status", "stop"):
        assert await cli(ReMe, ["daemon", action, f"config={config}"]) == action
    with pytest.raises(ValueError, match="instnace"):
        await cli(ReMe, ["daemon", "stop", f"config={config}", "workspace.instnace=typo"])
    with pytest.raises(ValueError, match="NOTE_FOLDER"):
        ReMe.plan({"config": str(config)})


def test_explain_reports_only_current_backend_options():
    plan = ReMe.plan({"config": "default_as"})
    path = "components.agent_wrapper.default"
    assert plan.explain(path)["source"].endswith("default_as.yaml")
    assert plan.explain(path + ".settings.session_max_bytes")["source"] == "schema default"
    assert plan.explain(path + ".refs.as_llm")["source"].endswith("default_as.yaml")
    for removed in (
        path + ".settings.model",
        "components.agent_wrapper.app.default",
        "components.codex_app_server.default.backend",
        "timezone.name",
        "workspace.",
    ):
        with pytest.raises(ValueError, match="Unknown configuration path"):
            plan.explain(removed)


def test_explain_checks_step_fields_before_reporting_the_list_source():
    plan = ReMe.plan({"plugins": ["file-system"]})
    path = "jobs.shell.steps.0"
    assert plan.explain(path + ".backend")["source"] == "plugin:file-system"
    with pytest.raises(ValueError, match="Unknown configuration path"):
        plan.explain(path + ".not_a_field")
