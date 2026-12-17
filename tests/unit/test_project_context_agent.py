"""Project bindings are loaded with the application, independently of workspace files."""

import pytest

from reme import Application
from reme.components.context_agent import ProjectContextAgent
from reme.config import resolve_app_config

AGENT = "project_context_agent"


def configuration(workspace, **options):
    return resolve_app_config(
        workspace_dir=str(workspace), log_config=False, log_to_file=False, log_to_console=False, **options
    )


@pytest.mark.asyncio
async def test_default_starts_with_no_project_bindings(tmp_path):
    async with Application(**configuration(tmp_path)) as app:
        agent = app.context.components["context_agent"][AGENT]
        assert isinstance(agent, ProjectContextAgent) and agent.is_started
        assert agent.projects == {}
        assert agent.match_project("/work/ReMe2") is None
        assert agent.inbox is app.context.components["inbox"][AGENT]
        assert (tmp_path / "agents" / AGENT / "TASK.md").is_file()


@pytest.mark.asyncio
async def test_file_system_starts_without_context_or_models(tmp_path):
    async with Application(**configuration(tmp_path, config="file_system")) as app:
        assert app.context.components.keys().isdisjoint(
            {"context_agent", "agent_wrapper", "as_llm", "inbox", "connector"}
        )
        assert not any((tmp_path / name).exists() for name in ("agents", "auto_memory", "dream_global"))


@pytest.mark.asyncio
async def test_project_bindings_follow_loaded_configuration(tmp_path):
    workspace = tmp_path / "workspace"
    config = tmp_path / "config.yaml"
    template = "extends: default\ncomponents:\n  context_agent:\n    project_context_agent:\n      projects:\n"
    config.write_text(template + "        reme: [/work/ReMe2, /work/ReMe3]\n", encoding="utf-8")
    async with Application(**configuration(workspace, config=str(config))) as app:
        agent = app.context.components["context_agent"][AGENT]
        assert agent.projects == {"reme": ["/work/ReMe2", "/work/ReMe3"]}
        assert agent.match_project("/work/ReMe2/sub") == "reme"
        settings = app.config.components["context_agent"][AGENT].model_dump()
        with pytest.raises(ValueError, match="belongs to both"):
            await app.replace_component(
                "context_agent", AGENT, config={**settings, "projects": {"a": ["/x"], "b": ["/x"]}}
            )
        assert app.context.components["context_agent"][AGENT] is agent
        replacement = await app.replace_component(
            "context_agent", AGENT, config={**settings, "projects": {"other": ["/work/ReMe2"]}}
        )
        assert replacement.match_project("/work/ReMe2") == "other"
        assert replacement.match_project("/work/ReMe3") is None

    config.write_text(template + "        reme: [/work/ReMe3]\n", encoding="utf-8")
    async with Application(**configuration(workspace, config=str(config))) as app:
        agent = app.context.components["context_agent"][AGENT]
        assert agent.match_project("/work/ReMe2") is None
        assert agent.match_project("/work/ReMe3") == "reme"
    assert not list(workspace.rglob("projects.yaml"))


def test_turns_and_sessions_use_the_same_deepest_root():
    agent = ProjectContextAgent(
        projects={
            "reme": ["/work/ReMe2", "/work/ReMe2/.", "/work/ReMe3"],
            "engine": ["/work/ReMe2/rust"],
            "axon": [r"D:\work\Axon2", "d:/WORK/axon2/"],
        }
    )
    assert agent.projects == {
        "reme": ["/work/ReMe2", "/work/ReMe3"],
        "engine": ["/work/ReMe2/rust"],
        "axon": [r"D:\work\Axon2"],
    }
    assert agent.match_project("/work/ReMe2/rust/src") == "engine"
    assert agent.match_project("/work/ReMe2/rust/../docs") == "reme"
    assert agent.match_project("/work/ReMe20") is None
    assert agent.match_project("/work/reme2") is None
    assert agent.match_project("D:/WORK/AXON2/tests") == "axon"
    assert agent.match_project(None) is None
    assert agent.match_project("relative") is None
    directories = ["/work/ReMe2", "d:/work/axon2", None, "/work/ReMe3", "/work/ReMe2/rust"]
    assert agent.project_names(directories) == ["reme", "axon", "engine"]


@pytest.mark.parametrize(
    "projects",
    [
        None,
        [],
        {"reme": "/work/ReMe2"},
        {"reme": [1]},
        {"reme": ["relative"]},
        {"reme": ["remefs://project/reme"]},
        {" ": ["/work"]},
        {"..": ["/work"]},
        {"a/b": ["/work"]},
        {"a": ["/work/repo"], "b": ["/work/other/../repo"]},
        {"a": ["D:/repo"], "b": [r"d:\REPO"]},
    ],
)
def test_invalid_bindings_are_rejected_at_initialization(projects):
    with pytest.raises(ValueError):
        ProjectContextAgent(projects=projects)
