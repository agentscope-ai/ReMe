"""Managed names must work on all supported filesystems without changing their spelling."""

import json
from io import BytesIO
from zipfile import ZipFile

import pytest
from native_cases import bind_component, invoke

from reme.core.schema.file_path import (
    RemePath,
    portable_filename_key,
    validate_portable_filename,
)
from reme.plugins.context.components.agent import PluginContextAgent
from reme.plugins.context.components.agent.remy import RemyAgent
from reme.plugins.context.components.resource_store.snapshot import SnapshotStore as CaptureStore
from reme.plugins.context.schema.session import Session
from reme.plugins.file_system import FileSystem
from reme.plugins.file_system.components.index.snapshot import SnapshotStore
from reme.plugins.file_system.components.storage import SQLiteStorage
from reme.plugins.file_system.runtime.files import ScopedFileOps
from reme.plugins.file_system.schema.file_system_config import FileLimits
from reme.plugins.file_system.transfer.files import entries


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "a/b",
        "a\\b",
        "a\x00b",
        "a\x7f",
        "end.",
        "end ",
        "CON",
        "PrN.txt",
        "aux .log",
        "NUL.tar.gz",
        "COM1",
        "lpt9.foo",
        "COM¹",
        "LPT²",
        "CONIN$",
        "CONOUT$.txt",
        *(f"a{char}b" for char in '<>:"|?*'),
    ],
)
def test_invalid_names(name):
    with pytest.raises(ValueError):
        validate_portable_filename(name)


def test_portability_is_specific_to_managed_names():
    for name in ("项目 1.2", "v1-test", ".hidden", "AUXiliary", "COM10", "LPT0"):
        validate_portable_filename(name)
    assert portable_filename_key("CAFÉ") == portable_filename_key("cafe\u0301")
    assert RemePath.from_relative("project/a?b").name == "a?b"


def test_filename_byte_limit_includes_generated_suffixes():
    validate_portable_filename("名" * 85)
    with pytest.raises(ValueError, match="255"):
        validate_portable_filename("名" * 85 + "x")
    session = Session("codex", "s" * 255)
    assert session.path(RemePath()).parent.name == session.session_id
    with pytest.raises(ValueError, match="255"):
        Session("codex", "s" * 256)
    with pytest.raises(ValueError, match="Reserved session"):
        Session("codex", "Baseline.JSON")
    with pytest.raises(ValueError, match="255"):
        SQLiteStorage(name="d" * 245)


@pytest.mark.parametrize("standalone", [True, False])
def test_component_directories_match_application_defaults_or_overrides(make_app, standalone):
    overrides = (
        {}
        if standalone
        else dict(agent_dir="state/sdk", storage_dir="state/db", index_dir="idx", resource_dir="assets")
    )
    app = make_app(**overrides)
    context = None if standalone else app
    storage = bind_component(context, SQLiteStorage(name="main"))
    fs = bind_component(context, FileSystem(refs={"storage": storage}))

    from reme_app.core.agent_sessions import agent_root
    from reme_app.components.agent_wrapper.codex import CodexAgentWrapper

    wrapper = bind_component(context, CodexAgentWrapper())
    if standalone:
        assert agent_root(wrapper) == wrapper.paths.workspace / "agents"
    else:
        assert agent_root(wrapper) == fs.paths.workspace / app.config.workspace.agent_dir
    assert str(storage.database) == f"{app.config.workspace.storage_dir}/sqlite/main.db"
    assert fs.index_dir.relative == app.config.workspace.index_dir


@pytest.mark.parametrize("name", ["AUTO_MEMORY", "Remy"])
def test_agent_aliases_cannot_redirect_saved_progress(tmp_path, name):
    from reme import ReMe

    with pytest.raises(ValueError, match="Agent directory conflict"):
        ReMe.plan(
            dict(
                workspace={"root": str(tmp_path)},
                components={"context_agent": {name: {"backend": "remy"}}},
            )
        )
    assert not (tmp_path / "agents").exists()


def test_managed_components_validate_paths(make_app):
    for component in (SQLiteStorage, RemyAgent):
        with pytest.raises(ValueError):
            component(name="NUL.txt")
    with pytest.raises(ValueError):
        bind_component(make_app(), CaptureStore(name="NUL.txt"))
    with pytest.raises(ValueError):
        SnapshotStore(None, "tag", "bad:name", {})
    with pytest.raises(ValueError):
        bind_component(make_app(), PluginContextAgent(name="LPT1", settings={"job_tools": []}))
    with pytest.raises(ValueError):
        Session("codex", "id*")
    with pytest.raises(ValueError):
        Session("con", "abc")


@pytest.mark.parametrize("names", [("a?b",), ("a*/ok",), ("dir/aux.txt",), ("CAFÉ/one", "cafe\u0301/two")])
def test_archive_names_are_checked_per_component(names):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for name in names:
            archive.writestr(name, "data")
    with ZipFile(data) as archive, pytest.raises(ValueError):
        entries(archive, FileLimits())


@pytest.mark.parametrize("sqlite", [False, True])
async def test_project_binding_rejects_aliases_before_writing(make_app, sqlite):
    components = {}
    if sqlite:
        components = {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}

    async def bind(name, path):
        return await invoke(app, "manage_project", action="bind", project_name=name, paths=[path])

    async with make_app("default", components=components) as app:
        assert (await bind("Café", "/work/a")).success
        for name in ("café", "Cafe\u0301", "NUL.md", "bad?", "end.", "end ", "inbox.JSON", "x" * 256):
            assert not (await bind(name, "/work/b")).success
        assert (await bind("Café", "/work/b")).success
        assert (await bind("项目 1", r"C:\work\c")).success

    async with make_app("default", components=components) as app:
        agent = await app.component("context_agent", "auto_project")
        assert agent.projects == {"Café": ["/work/a", "/work/b"], "项目 1": [r"C:\work\c"]}
        assert (await invoke(app, "manage_project", action="update_task", project_name="Café", task="Keep")).success
        assert (
            await invoke(app, "manage_project", action="unbind", project_name="Café", paths=["/work/a", "/work/b"])
        ).success

    async with make_app("default", components=components) as app:
        assert "Café" not in (await app.component("context_agent", "auto_project")).projects
        assert not (await invoke(app, "manage_project", action="replace", project_name="Café", paths=["/new"])).success
        assert (await bind("Other", "/other")).success
        assert not (await bind("CAFÉ", "/work/new")).success
        assert (await bind("Café", "/work/new")).success
        task = await invoke(app, "manage_project", action="get_task", project_name="Café")
        assert task.answer["task"] == "Keep"


async def test_project_binding_checks_only_target_paths(make_app, tmp_path, monkeypatch):
    def no_scan(*args, **kwargs):
        pytest.fail("Project binding must not enumerate sibling entries")

    async def change(action, name):
        return await invoke(app, "manage_project", action=action, project_name=name, paths=["/work"])

    async with make_app("default") as app:
        notes = tmp_path / "workspace/project"
        tasks = tmp_path / "workspace/agents/auto_project"
        (notes / "Mailer").mkdir(parents=True)
        tasks.mkdir(parents=True, exist_ok=True)
        (notes / "blocked").touch()
        (tasks / "occupied").touch()
        monkeypatch.setattr(ScopedFileOps, "iterdir", no_scan)
        assert not (await change("bind", "blocked")).success
        assert not (await change("bind", "occupied")).success
        assert (await change("bind", "Mailer")).success
        assert (await change("unbind", "Mailer")).success
        assert not (await change("bind", "mailer")).success
        assert (await change("bind", "Mailer")).success


@pytest.mark.parametrize("alias", ["AUX", "mailer"])
async def test_invalid_persisted_projects_fail_at_startup(make_app, tmp_path, alias):
    settings = tmp_path / "workspace/agents/auto_project/agent.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"projects": {"Mailer": ["/a"], alias: ["/b"]}}))
    with pytest.raises(ValueError, match="filename|project name"):
        async with make_app("default"):
            pytest.fail("Loaded invalid project bindings")
