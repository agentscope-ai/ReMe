"""Tests for shared agent wrapper behavior."""

import asyncio
import os
import signal
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from reme.components.agent.agent_wrapper import (
    AsAgentWrapper,
    BaseAgentWrapper,
    CcAgentWrapper,
    CodexAgentWrapper,
    handle_session_command,
)
from reme.components.agent.agent_wrapper import base as base_agent_wrapper
from reme.components.agent.agent_wrapper.agentscope import wrapper as agentscope_wrapper
from reme.components.agent.agent_wrapper.agentscope.wrapper import WorkspaceBackend
from reme.core import component as base_component
from reme.core.context import ApplicationContext


class _VersionedAgentWrapper(BaseAgentWrapper):
    SDK_PACKAGE = "example-agent-sdk"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.compacted_session = ""

    async def reply(self, inputs, **kwargs) -> dict:
        return {"inputs": inputs, "kwargs": kwargs}

    async def compact_session(self, session_id: str) -> None:
        self.compacted_session = session_id


def test_init_logs_sdk_version(monkeypatch):
    """An SDK-backed wrapper logs its installed distribution version."""
    logger = MagicMock()
    logger.bind.return_value = logger
    monkeypatch.setattr(base_component, "get_logger", MagicMock(return_value=logger))
    monkeypatch.setattr(base_agent_wrapper.metadata, "version", lambda package: "1.2.3")

    _VersionedAgentWrapper(name="versioned")

    logger.info.assert_called_once_with("Agent SDK name=versioned package=example-agent-sdk version=1.2.3")


def test_init_logs_unknown_when_sdk_distribution_metadata_is_missing(monkeypatch):
    """Missing distribution metadata does not prevent wrapper initialization."""
    logger = MagicMock()
    logger.bind.return_value = logger
    monkeypatch.setattr(base_component, "get_logger", MagicMock(return_value=logger))

    def missing_version(package):
        raise base_agent_wrapper.metadata.PackageNotFoundError(package)

    monkeypatch.setattr(base_agent_wrapper.metadata, "version", missing_version)

    _VersionedAgentWrapper()

    logger.info.assert_called_once_with(
        "Agent SDK name=_VersionedAgentWrapper package=example-agent-sdk version=unknown",
    )


@pytest.mark.asyncio
async def test_session_commands_are_backend_neutral():
    """Session commands work independently from a chat transport."""
    wrapper = _VersionedAgentWrapper()

    assert await handle_session_command(wrapper, "hello", "session-1") is None
    assert (await handle_session_command(wrapper, "/clear", "session-1")).session_id is None
    unavailable = await handle_session_command(wrapper, "/compact", None)
    assert unavailable.answer == "No active conversation to compact."

    compacted = await handle_session_command(wrapper, "/compact", "session-1")
    assert compacted.session_id == "session-1"
    assert wrapper.compacted_session == "session-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper_class", [BaseAgentWrapper])
async def test_session_path_lookup_is_explicitly_unsupported(tmp_path, wrapper_class):
    """Backends without native path lookup raise the shared capability error."""
    wrapper = wrapper_class(app_context=ApplicationContext(workspace_dir=str(tmp_path)))

    with pytest.raises(NotImplementedError, match=f"{wrapper_class.__name__} does not support session path lookup"):
        await wrapper.get_session_path("session-1")


@pytest.mark.parametrize(
    ("wrapper_class", "sdk_package"),
    [
        (AsAgentWrapper, "agentscope"),
        (CcAgentWrapper, "claude-agent-sdk"),
        (CodexAgentWrapper, "openai-codex"),
    ],
)
def test_agent_wrappers_declare_sdk_package(wrapper_class, sdk_package):
    """Each concrete backend identifies the distribution that provides its SDK."""
    assert wrapper_class.SDK_PACKAGE == sdk_package


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper_class", [AsAgentWrapper, CcAgentWrapper, CodexAgentWrapper])
async def test_native_tools_are_one_boolean_setting_for_all_backends(wrapper_class, tmp_path):
    """New sessions take call overrides before component defaults and require a real boolean."""
    context = ApplicationContext(workspace_dir=str(tmp_path))
    default = wrapper_class(app_context=context)
    enabled = wrapper_class(app_context=context, native_tools=True)
    assert (await default._session_options({}))[0]["native_tools"] is False
    assert (await default._session_options({"native_tools": True}))[0]["native_tools"] is True
    assert (await enabled._session_options({}))[0]["native_tools"] is True
    assert (await enabled._session_options({"native_tools": False}))[0]["native_tools"] is False
    with pytest.raises(ValueError, match="native_tools"):
        await default._session_options({"native_tools": "false"})


def test_project_path_is_independent_from_runtime_workspace(tmp_path):
    """Project assets can live outside the runtime workspace."""
    workspace = tmp_path / "project" / ".reme"
    wrapper = _VersionedAgentWrapper(
        app_context=ApplicationContext(workspace_dir=str(workspace)),
        project_path="..",
    )

    assert wrapper.workspace_path == workspace
    assert wrapper.project_path == tmp_path / "project"
    assert wrapper.cwd == tmp_path / "project"


@pytest.mark.asyncio
async def test_agentscope_backend_passes_configured_environment_to_bash(tmp_path, monkeypatch):
    """AgentScope subprocesses receive config environment values explicitly."""
    monkeypatch.setenv("REME_AGENT_ENV_TEST", "parent")
    backend = WorkspaceBackend(str(tmp_path), {"REME_AGENT_ENV_TEST": "configured"})

    result = await backend.exec_shell(
        [sys.executable, "-c", "import os; print(os.environ['REME_AGENT_ENV_TEST'])"],
        cwd=str(tmp_path),
    )

    assert result.exit_code == 0
    assert result.stdout == b"configured\n"


@pytest.mark.asyncio
async def test_agentscope_backend_cancel_kills_and_reaps_before_returning(tmp_path, monkeypatch):
    """Repeated cancellation cannot release the tool while its child still runs."""
    entered, reaping, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def communicate():
        if not entered.is_set():
            entered.set()
            await asyncio.Event().wait()
        reaping.set()
        await release.wait()
        return b"", b""

    process = SimpleNamespace(
        pid=12345,
        returncode=None,
        kill=MagicMock(),
        communicate=AsyncMock(side_effect=communicate),
    )
    spawn = AsyncMock(return_value=process)
    kill_group = MagicMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    if os.name != "nt":
        monkeypatch.setattr(os, "killpg", kill_group)
    task = asyncio.create_task(WorkspaceBackend(str(tmp_path)).exec_shell(["test-command"]))
    await entered.wait()
    task.cancel()
    try:
        await asyncio.wait_for(reaping.wait(), 0.2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        if os.name != "nt":
            kill_group.assert_called_once_with(process.pid, signal.SIGKILL)
            assert spawn.call_args.kwargs["start_new_session"]
        else:
            process.kill.assert_called_once_with()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_kwargs", "expected"),
    [
        ({}, []),
        ({"native_tools": True}, "all"),
        ({"native_tools": True, "builtin_tools": ["read"]}, ["read"]),
    ],
)
async def test_agentscope_builtin_tools_are_opt_in(tmp_path, monkeypatch, reply_kwargs, expected):
    """AgentScope loads no built-in tools unless a caller explicitly opts in."""
    wrapper = AsAgentWrapper(app_context=ApplicationContext(workspace_dir=str(tmp_path)), as_llm="")
    wrapper.as_llm = SimpleNamespace(model=object())
    observed = {}

    def builtin_tools(names, *, sequential_tool_calls=False):
        observed["names"] = names
        observed["sequential_tool_calls"] = sequential_tool_calls
        return []

    class FakeAgent:
        """Minimal constructor double for AgentScope Agent."""

        def __init__(self, **kwargs):
            self.state = kwargs["state"]

    monkeypatch.setattr(wrapper, "_builtin_tools", builtin_tools)
    monkeypatch.setattr(agentscope_wrapper, "Agent", FakeAgent)

    await wrapper._build_agent("hello", **reply_kwargs)  # pylint: disable=protected-access

    assert observed == {"names": expected, "sequential_tool_calls": True}


@pytest.mark.asyncio
async def test_agentscope_structured_output_uses_model_tool_choice_policy(tmp_path, monkeypatch):
    """AgentScope selects the compatible tool choice for structured output."""
    observed = {}

    class FakeModel:
        """Record structured-output arguments."""

        async def generate_structured_output(self, **kwargs):
            """Return a successful structured response."""
            observed.update(kwargs)
            from agentscope.model import StructuredResponse

            return StructuredResponse(content={"ok": True})

    class FakeAgent:
        """Minimal AgentScope agent."""

        state = SimpleNamespace(session_id="session-1", context=["context"])

        @staticmethod
        async def reply_stream(_inputs, **_kwargs):
            """Stream real SDK termination and message shapes."""
            from agentscope.event import ReplyEndEvent
            from agentscope.message import AssistantMsg

            yield ReplyEndEvent(session_id="session-1", reply_id="reply", finished_reason="completed")
            yield AssistantMsg(name="agent", content="answer", finished_reason="completed")

    wrapper = AsAgentWrapper(app_context=ApplicationContext(workspace_dir=str(tmp_path)), as_llm="")
    wrapper.as_llm = SimpleNamespace(model=FakeModel())

    async def build_agent(inputs, **_kwargs):
        """Return the fake AgentScope agent."""
        return FakeAgent(), inputs

    async def dump_state(_state):
        """Skip session persistence."""
        return None

    monkeypatch.setattr(wrapper, "_build_agent", build_agent)
    monkeypatch.setattr(wrapper._sessions, "save", dump_state)  # pylint: disable=protected-access

    result = await wrapper.reply("hello", output_schema={"type": "object"})

    assert observed == {
        "messages": ["context"],
        "structured_model": {"type": "object"},
    }
    assert result["structured_output"] == {"ok": True}


@pytest.mark.asyncio
async def test_default_job_scope_is_shared_with_mcp_and_pinned_on_resume(tmp_path):
    from reme.jobs import SequentialJob, StreamJob
    from reme.core.job_scope import service_tool_scope

    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    wrapper = AsAgentWrapper(as_llm="", app_context=ctx, transfer_dir=tmp_path.resolve())
    for name in ["read_notes", "unused", "private_job", "disabled", "upload", "download", "chat"]:
        cls = StreamJob if name == "chat" else SequentialJob
        ctx.jobs[name] = cls(name=name, app_context=ctx, enable_serve=name != "private_job", enabled=name != "disabled")
    ctx.app_config.service.jobs = sorted(set(ctx.jobs) - {"unused"})
    options, binding = await wrapper._session_options({})
    assert options["job_tools"] == ["download", "read_notes", "upload"] and options["native_tools"] is False
    await wrapper._save_binding("initial", binding)
    ctx.jobs["new_job"] = SequentialJob(name="new_job", app_context=ctx)
    ctx.app_config.service.jobs.append("new_job")
    assert (await wrapper._session_options({}))[0]["job_tools"] == ["download", "new_job", "read_notes", "upload"]
    for extra in ({}, {"job_tools": "all"}, {"fork_session": True}):
        resumed, _ = await wrapper._session_options({"resume": "initial", **extra})
        assert resumed["job_tools"] == ["download", "read_notes", "upload"] and resumed["native_tools"] is False
    assert (await wrapper._session_options({"job_tools": []}))[0]["job_tools"] == []
    with pytest.raises(ValueError, match="native_tools"):
        await wrapper._session_options({"resume": "initial", "native_tools": True})
    with service_tool_scope({"new_job"}):
        assert (await wrapper._session_options({}))[0]["job_tools"] == ["new_job"]
        with pytest.raises(ValueError, match="unavailable"):
            await wrapper._session_options({"resume": "initial"})
