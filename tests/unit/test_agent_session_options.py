"""Session calls respect the agent wrapper configuration."""

import asyncio
import json
import os
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from agentscope.message import TextBlock
from agentscope.model import ChatResponse, ChatUsage, FinishedReason, StructuredResponse
from native_cases import bind_component
from pydantic import BaseModel
from reme_app.components.agent_wrapper.agentscope import AsAgentWrapper
from reme_app.components.agent_wrapper.claude_code import (
    CcAgentWrapper,
    CcFileSessionStore,
)
from reme_app.components.agent_wrapper.codex import CodexAgentWrapper
from reme_app.core import Caller
from reme_app.core.access import current_caller
from reme_app.schema.agent import AgentChunk, collect_reply, replay_reply


@pytest.mark.parametrize("preset", ["default", "default_as", "default_cc"])
async def test_session_calls_reject_wrapper_overrides(make_app, preset):
    async with make_app(preset) as app:
        agent = await app.component("agent_wrapper")
        for key in (
            "cwd",
            "base_system_prompt",
            "system_prompt",
            "skills",
            "base_instructions",
            "invocation",
            "bound_tools",
            "isolated",
            "job_tools",
            "native_tools",
            "mcp_servers",
            "tools",
            "config",
        ):
            with pytest.raises(TypeError, match=key):
                await agent.reply("test", resume="existing", **{key: None})
            with pytest.raises(TypeError, match=key):
                await agent.create_session(resume="existing", fork_session=True, **{key: None})
        with pytest.raises(TypeError, match="job_tools"):
            await agent.reply("test", job_tools=[])


@pytest.mark.parametrize("wrapper", [AsAgentWrapper, CcAgentWrapper, CodexAgentWrapper])
def test_output_schema_is_scoped_to_one_call(make_app, wrapper):
    class Answer(BaseModel):
        text: str

    default = {"type": "object", "title": "Default"}
    agent = bind_component(make_app(), wrapper(settings={"output_schema": default.copy()}))
    assert agent._session_options({"output_schema": Answer})["output_schema"] == Answer.model_json_schema()
    assert agent._session_options({"output_schema": None})["output_schema"] is None
    with pytest.raises(TypeError, match="output_schema"):
        agent._session_options({"output_schema": Answer(text="example")})
    assert agent._session_options({})["output_schema"] == default


@pytest.mark.parametrize("wrapper", [AsAgentWrapper, CcAgentWrapper])
async def test_isolated_wrappers_reject_persistent_session_creation(make_app, wrapper):
    agent = bind_component(make_app(), wrapper(settings={"isolated": True}))
    with patch.object(CcAgentWrapper, "_build_options", side_effect=AssertionError("Claude SDK invoked")):
        with pytest.raises(ValueError, match="isolated"):
            await agent.create_session()
    assert not agent.session_path.exists()


async def test_agentscope_skips_persistence_only_for_background_batches(make_app):
    async with make_app("default_as") as app:
        agent = await app.component("agent_wrapper")
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text="synthetic evidence")], is_last=True)
        agent.as_llm.model = model
        background = (await app.component("context_agent", "auto_memory")).agent_wrapper
        assert agent.as_llm is background.as_llm
        batch = await background.reply("one shot")
        assert batch["status"] == "completed"
        assert not (await background.get_session_path(batch["session_id"])).exists()
        user = await agent.reply("save this")
        assert (await agent.get_session_path(user["session_id"])).exists()
        assert (await agent.reply("follow up", resume=user["session_id"]))["session_id"] == user["session_id"]


async def test_agentscope_resume_uses_current_wrapper_settings(make_app):
    def configured(prompt, job):
        wrapper = {"base_system_prompt": prompt, "job_tools": [job]}
        return make_app("default_as", components={"agent_wrapper": {"default": wrapper}})

    async with configured("Initial prompt", "version") as app:
        session = await (await app.component("agent_wrapper")).create_session()

    async with configured("Updated prompt", "help") as app:
        agent = await app.component("agent_wrapper")
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text="ok")], is_last=True)
        agent.as_llm.model = model
        reply = await agent.reply("hello", resume=session)
        assert reply["status"] == "completed"
        request = model.await_args.kwargs
        assert "Updated prompt" in request["messages"][0].content[0].text
        assert [tool["function"]["name"] for tool in request["tools"]] == ["reme_help"]


async def test_codex_context_session_uses_its_owner_for_lookup_and_cleanup(make_app, monkeypatch):
    @asynccontextmanager
    async def failing_thread(*args, **kwargs):
        yield SimpleNamespace(id="pending")
        raise OSError("session cleanup failed")

    async with make_app("default") as app:
        wrapper = (await app.component("context_agent", "auto_memory")).agent_wrapper
        isolated = SimpleNamespace(
            thread=failing_thread,
            release_session=AsyncMock(),
            get_session_path=AsyncMock(return_value=None),
        )
        monkeypatch.setattr(wrapper.app_server, "for_context", lambda: isolated)
        ordinary = AsyncMock(side_effect=AssertionError("used ordinary Codex home"))
        monkeypatch.setattr(wrapper.app_server, "_get_client", ordinary)

        assert await wrapper.get_session_path("ephemeral") is None
        with pytest.raises(OSError, match="session cleanup failed"):
            await wrapper.create_session()
        isolated.get_session_path.assert_awaited_once_with("ephemeral")
        isolated.release_session.assert_awaited_once_with("pending")


async def test_read_only_wrapper_rejects_download_even_with_a_directory_grant(make_app, tmp_path):
    settings = {"base_system_prompt": "Reader", "job_tools": ["download"], "sandbox": "read-only"}
    async with make_app(transfer_dirs={"reader": str(tmp_path)}) as app:
        agent = bind_component(app, CodexAgentWrapper(name="reader", settings=settings))
        with pytest.raises(ValueError, match="Transfer tool unavailable: download"), agent._invocation({}):
            pytest.fail("a read-only wrapper was granted a download tool")


async def test_codex_resume_keeps_native_instructions_and_rechecks_access(make_app):
    async with make_app("default") as app:
        agent = bind_component(
            app, CodexAgentWrapper(settings={"base_system_prompt": "Reader", "job_tools": ["shell"]})
        )
        with agent._invocation({"resume": "existing"}) as options:
            thread = agent._thread_options(options)
            assert "base_instructions" not in thread and "developer_instructions" not in thread
            assert [job.name for job in options["bound_tools"]] == ["shell"]
        background = (await app.component("context_agent", "auto_memory")).agent_wrapper
        with pytest.raises(ValueError, match="new session"):
            await background.reply("hello", resume="existing")
        with pytest.raises(TypeError, match="job_tools"):
            await background.reply("hello", job_tools=["version"])


@pytest.mark.parametrize("option", ["base_system_promt", "job_tool", "native_tool", "project_path"])
def test_unknown_wrapper_options_are_rejected(make_app, option):
    for cls in (AsAgentWrapper, CcAgentWrapper, CodexAgentWrapper):
        with pytest.raises(ValueError, match=option):
            bind_component(make_app(), cls(settings={option: "test"}))


@pytest.mark.parametrize("wrapper", [AsAgentWrapper, CcAgentWrapper, CodexAgentWrapper])
def test_wrapper_working_directory(make_app, tmp_path, wrapper):
    context = make_app()
    workspace = tmp_path / "workspace"
    assert bind_component(context, wrapper()).cwd == workspace
    assert bind_component(context, wrapper(settings={"cwd": "notes"})).cwd == workspace / "notes"
    assert bind_component(context, wrapper(settings={"cwd": tmp_path})).cwd == tmp_path


@pytest.mark.parametrize(
    "options,count,error",
    [({"enabled": False}, 1, ValueError), ({}, 2, ValueError)],
)
async def test_codex_rejects_invalid_tools_before_connecting(make_app, monkeypatch, options, count, error):
    from reme_app.components.codex_app_server.sdk import (
        SdkCodexAppServer,
    )

    job = make_app(jobs={"version": options}).job_manager.jobs["version"]
    server = SdkCodexAppServer()
    client = AsyncMock(side_effect=AssertionError("unexpected Codex connection"))
    monkeypatch.setattr(server, "_get_client", client)
    with pytest.raises(error, match="job_tools|Duplicate Codex tool"):
        async with server.thread(jobs=[job] * count):
            pytest.fail("invalid tool reached a thread")
    client.assert_not_awaited()
    assert not server.is_started


@pytest.mark.parametrize("preset", ["default_cc", "default_as"])
async def test_file_session_ids_are_validated_before_opening_a_client(make_app, preset):
    async with make_app(preset) as app:
        agent = await app.component("agent_wrapper")
        source = str(uuid4())
        with pytest.raises(ValueError, match="requires resume"):
            await agent.create_session(fork_session=True)
        with pytest.raises(ValueError, match="different session_id"):
            await agent.create_session(resume=source, fork_session=True, session_id=source.upper())
        with pytest.raises(ValueError, match="valid UUID"):
            await agent.create_session(session_id="../outside")


@pytest.mark.parametrize("close_early", [False, True])
async def test_agentscope_usage_is_available_before_reply_end(make_app, close_early):
    async with make_app("default_as") as app:
        wrapper = await app.component("agent_wrapper")
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        usage = ChatUsage(input_tokens=7, output_tokens=3, cache_input_tokens=2, time=0)
        model.return_value = ChatResponse(content=[TextBlock(text="ok")], is_last=True, usage=usage)
        wrapper.as_llm.model = model

        snapshots = []
        async with aclosing(wrapper.reply_stream("hello")) as stream:
            async for event in stream:
                if event.chunk_type == "usage" and event.event == "end":
                    snapshots.append(event)
                    if close_early:
                        break

        (snapshot,) = snapshots
        expected = {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
        assert snapshot.chunk == expected
        assert (await wrapper.get_session_path(snapshot.session_id)).is_file()
        assert (snapshot.input_tokens, snapshot.output_tokens) == (7, 3)
        assert snapshot.turn_id == snapshot.message_id == snapshot.metadata["native"]["reply_id"]
        assert snapshot.metadata["native"]["cache_input_tokens"] == 2
        assert "usage" not in snapshot.metadata


@pytest.mark.parametrize("reason,text", [("content_filter", ""), ("content_filter", "partial"), ("completed", "")])
async def test_agentscope_filtered_model_call_overrides_completed_reply(make_app, reason, text):
    async with make_app("default_as") as app:
        wrapper = await app.component("agent_wrapper")
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text=text)], is_last=True, finished_reason=reason)
        wrapper.as_llm.model = model
        reply = await wrapper.reply("hello")
        assert reply["result"] == text
        assert reply["status"] == ("failed" if reason == "content_filter" else "completed")
        assert reply["events"][-1]["metadata"]["native"]["finished_reason"] == "completed"
        if reason == "content_filter":
            assert "content_filter" in reply["error"]


@pytest.mark.parametrize(
    "reason,status",
    [
        (FinishedReason.COMPLETED, "completed"),
        (FinishedReason.CONTENT_FILTER, "failed"),
        (FinishedReason.INTERRUPTED, "interrupted"),
    ],
)
async def test_agentscope_structured_output_finishes_the_reply(make_app, reason, status):
    async with make_app("default_as") as app:
        wrapper = await app.component("agent_wrapper")
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        usage = ChatUsage(input_tokens=7, output_tokens=3, time=0)
        model.return_value = ChatResponse(content=[TextBlock(text="ok")], is_last=True, usage=usage)
        model.generate_structured_output.return_value = StructuredResponse(
            content={"answer": "ok"},
            finished_reason=reason,
            usage=usage,
        )
        wrapper.as_llm.model = model

        reply = await wrapper.reply("hello", output_schema={"type": "object"})

        assert reply["status"] == reply["events"][-1]["status"] == status
        assert reply["raw"]["message"]["finished_reason"] == "completed"
        assert reply["raw"]["structured_response"]["finished_reason"] == reason
        assert reply["structured_output"] == {"answer": "ok"}
        assert reply["usage"] == {"input_tokens": 14, "output_tokens": 6, "total_tokens": 20}
        assert reply["events"][-1]["chunk"]["usage"] == reply["usage"]
        if status == "failed":
            assert reason in reply["error"]


async def test_agentscope_native_fork_is_independent(make_app):
    async with make_app("default_as") as app:
        wrapper = await app.component("agent_wrapper")
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text="ok")], is_last=True)
        wrapper.as_llm.model = model
        source = (await wrapper.reply("first"))["session_id"]
        path = await wrapper.get_session_path(source)
        initial = json.loads(path.read_text())
        assert initial["session_id"] == source and initial["context"]
        child = await wrapper.create_session(resume=source, fork_session=True)
        assert child != source
        child_path = await wrapper.get_session_path(child)
        assert json.loads(child_path.read_text())["context"] == initial["context"]
        with pytest.raises(FileExistsError):
            await wrapper.create_session(session_id=source)
        assert (await wrapper.reply("second", resume=child))["status"] == "completed"
        assert json.loads(path.read_text()) == initial
        assert len(json.loads(child_path.read_text())["context"]) > len(initial["context"])


async def test_claude_rejects_non_text_before_creating_a_session(make_app):
    wrapper = bind_component(make_app(), CcAgentWrapper())
    with pytest.raises(NotImplementedError, match="Only string input"):
        await wrapper.reply(["hello"])
    assert not wrapper.session_path.exists()


async def _seed_claude_files(options):
    """Simulate the SDK's local write and optional mirror without calling a model."""
    from claude_agent_sdk import project_key_for_directory

    key = {"project_key": project_key_for_directory(str(options.cwd)), "session_id": options.session_id}
    entries = [{"type": "user", "uuid": str(uuid4())}]
    local = CcFileSessionStore(Path(options.env["CLAUDE_CONFIG_DIR"]) / "projects")
    await local.append(key, entries)
    if options.session_store is not None:
        await options.session_store.append(key, entries)


async def test_claude_wrappers_own_their_sessions(make_app, monkeypatch):
    components = {"agent_wrapper": {"second": {"backend": "claude_code"}}}
    async with make_app("default_cc", components=components) as app:
        first = await app.component("agent_wrapper")
        second = await app.component("agent_wrapper", "second")

        for wrapper in (first, second):
            monkeypatch.setattr(wrapper, "_seed_session", _seed_claude_files)
        session = await first.create_session()
        first_path = await first.get_session_path(session)
        assert first_path.is_file()
        assert not (await second.get_session_path(session)).exists()
        with pytest.raises(PermissionError):
            await second.create_session(resume=session)
        with pytest.raises(PermissionError):
            await second.create_session(resume=session, fork_session=True)
        assert await second.create_session(continue_conversation=True) != session
        async with first._sessions.lease(session):
            assert not second._sessions.in_use(session)
            await second.create_session(session_id=session)
        assert not first_path.samefile(await second.get_session_path(session))

    async with make_app("default_cc", components=components) as app:
        restored = await app.component("agent_wrapper")
        assert await restored.create_session(resume=session) == session
        assert await restored.get_session_path(session) == first_path


@pytest.mark.parametrize("shared", ["private_dir", "config_dir", "mirror"])
async def test_claude_external_session_has_one_writer(make_app, tmp_path, monkeypatch, shared):
    app = make_app()
    session = str(uuid4())

    def build(name, **settings):
        return bind_component(app, CcAgentWrapper(name=name, settings=settings))

    if shared == "private_dir":
        first = build("first")
        second = build("second", env={"CLAUDE_CONFIG_DIR": str(first.session_path)})
    elif shared == "config_dir":
        env = {"CLAUDE_CONFIG_DIR": str(tmp_path / "shared")}
        first = build("first", env=env, session_store=CcFileSessionStore(tmp_path / "first"))
        second = build("second", env=env, session_store=CcFileSessionStore(tmp_path / "second"))
    else:
        first = build("first", session_store=CcFileSessionStore(tmp_path / "mirror"))
        second = build("second", session_store=CcFileSessionStore(tmp_path / "mirror"))

    seed = AsyncMock(side_effect=_seed_claude_files)
    for wrapper in (first, second):
        monkeypatch.setattr(wrapper, "_seed_session", seed)
    results = await asyncio.gather(
        first.create_session(session_id=session), second.create_session(session_id=session), return_exceptions=True
    )
    seed.assert_awaited_once()
    assert results.count(session) == 1
    for wrapper, result in zip((first, second), results):
        if result != session:
            assert isinstance(result, FileExistsError)
            with pytest.raises(PermissionError):
                await wrapper.create_session(resume=session)


async def test_claude_session_conflicts_leave_the_original_intact(make_app, monkeypatch):
    wrapper = bind_component(make_app(), CcAgentWrapper())
    session_id = str(uuid4())
    lock = wrapper._sessions.lease(session_id)
    path = await wrapper.get_session_path(session_id)

    async def seed(options):
        assert lock.locked() and options.session_id == session_id
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"type":"user"}\n')

    monkeypatch.setattr(wrapper, "_seed_session", seed)
    assert await wrapper.create_session(session_id=session_id) == session_id
    assert not lock.locked()
    with patch.object(wrapper._sessions, "save", side_effect=AssertionError("overwrote session metadata")):
        with pytest.raises(FileExistsError):
            await wrapper.create_session(session_id=session_id)
        assert not lock.locked()
        with pytest.raises(FileExistsError):
            await wrapper.reply("duplicate", session_id=session_id)
        assert not lock.locked()
    assert path.read_text() == '{"type":"user"}\n'


async def test_claude_continue_without_a_message(make_app):
    wrapper = bind_component(make_app(), CcAgentWrapper())

    async def seed(options):
        path = await wrapper.get_session_path(options.session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"type":"user"}\n')

    with patch.object(wrapper, "_seed_session", side_effect=seed):
        session_id = await wrapper.create_session()
    # Even a newer transcript may not be opened until ownership is verified.
    from os import utime

    path = await wrapper.get_session_path(session_id)
    utime(path, (1, 1))
    path.with_name(f"{uuid4()}.jsonl").write_text("invalid unowned transcript\n")
    with patch.object(wrapper, "_build_options", wraps=wrapper._build_options) as build:
        assert await wrapper.create_session(continue_conversation=True) == session_id
    build.assert_called_once()
    with pytest.raises(ValueError, match="unless fork_session=True"):
        await wrapper.create_session(continue_conversation=True, session_id=str(uuid4()))


async def test_claude_closes_sdk_before_unlocking_on_early_exit(make_app, monkeypatch):
    from claude_agent_sdk import SystemMessage

    wrapper = bind_component(make_app(), CcAgentWrapper())
    session_id = str(uuid4())
    lock = wrapper._sessions.lease(session_id)
    closed = []

    async def query(*, prompt, options):
        try:
            yield SystemMessage(subtype="init", data={})
        finally:
            closed.append(lock.locked())

    monkeypatch.setattr("claude_agent_sdk.query", query)
    stream = wrapper.reply_stream("hello", session_id=session_id)
    start = await anext(stream)
    await stream.aclose()
    assert (start.chunk_type, start.session_id) == ("reply_start", session_id)
    assert closed == [True] and not lock.locked()


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        (None, None),
        ({}, None),
        ({"cache_read_input_tokens": 4}, None),
        ({"input_tokens": None, "output_tokens": 3}, {"input_tokens": 0, "output_tokens": 3, "total_tokens": 3}),
        ({"input_tokens": 0, "output_tokens": 0}, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}),
    ],
)
async def test_claude_distinguishes_missing_usage_from_zero(make_app, monkeypatch, reported, expected):
    from claude_agent_sdk import ResultMessage

    async def query(*, prompt, options):
        yield ResultMessage(
            subtype="error_during_execution",
            duration_ms=2,
            duration_api_ms=1,
            is_error=True,
            num_turns=0,
            session_id=options.session_id,
            result="failed",
            usage=reported,
            api_error_status=503,
        )

    monkeypatch.setattr("claude_agent_sdk.query", query)
    wrapper = bind_component(make_app(), CcAgentWrapper())
    reply = await wrapper.reply("test")
    assert reply["status"] == "failed" and reply["usage"] == expected
    (error,) = [event for event in reply["events"] if event["chunk_type"] == "error"]
    assert error["metadata"]["api_error_status"] == reply["raw"]["api_error_status"] == 503
    snapshots = [event["chunk"] for event in reply["events"] if event["chunk_type"] == "usage"]
    assert snapshots == ([] if expected is None else [expected])


async def test_claude_native_turn_and_resume(make_app, monkeypatch):
    from dataclasses import asdict

    import claude_agent_sdk as sdk

    seen = []
    nested_session = str(uuid4())

    async def query(*, prompt, options):
        assert not options.continue_conversation
        (message,) = [frame async for frame in prompt]
        seen.append((message["message"]["content"], options.session_id, options.resume, str(options.cwd)))
        target = options.session_id or options.resume
        yield sdk.SystemMessage(subtype="init", data={"session_id": target})
        yield sdk.UserMessage(content="input")
        yield sdk.StreamEvent(
            uuid=str(uuid4()),
            session_id=nested_session,
            parent_tool_use_id="tool",
            event={"type": "message_start", "message": {"id": "nested"}},
        )
        yield sdk.AssistantMessage(
            model="test",
            content=[sdk.TextBlock(text="ok"), sdk.ThinkingBlock(thinking="plan", signature="sig")],
        )
        yield sdk.ResultMessage(
            subtype="success",
            duration_ms=2,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id=target,
            result="ok",
            usage={"input_tokens": 3, "output_tokens": 1},
            permission_denials=[{"tool_name": "read"}],
        )

    monkeypatch.setattr("claude_agent_sdk.query", query)
    async with make_app("default_cc", components={"agent_wrapper": {"default": {"cwd": "notes"}}}) as app:
        wrapper = await app.component("agent_wrapper")

        async def check_chunk(chunk):
            assert wrapper._sessions.in_use(chunk.session_id) == (chunk.chunk_type != "reply_end")
            if chunk.chunk_type == "usage":
                chunk.metadata["native"]["usage"].clear()

        with patch.object(wrapper, "_serialize", wraps=wrapper._serialize) as serialize:
            first = await collect_reply(wrapper.reply_stream("first"), check_chunk)
        snapshots = [event for event in first["events"] if "native" in event["metadata"]]
        assert [event["chunk_type"] for event in snapshots] == ["data", "data", "data", "content", "usage"]
        assert snapshots[1]["chunk"] is None and snapshots[1]["metadata"]["visibility"] == "diagnostic"
        assert snapshots[1]["session_id"] == first["session_id"] and snapshots[1]["turn_id"] == snapshots[0]["turn_id"]
        native = [event["metadata"]["native"] for event in snapshots]
        assert native == [asdict(call.args[0]) for call in serialize.call_args_list]
        assert first["raw"] == native[-1]
        assert await collect_reply(replay_reply(first)) == first

        session = first["session_id"]
        assert session and first["result"] == "ok"
        nested = next(e for e in first["events"] if e["metadata"].get("parent_tool_use_id") == "tool")
        assert nested["metadata"]["native"]["session_id"] == nested_session
        assert first["usage"]["input_tokens"] == 3
        usage = next(event for event in first["events"] if event["chunk_type"] == "usage")
        assert usage["chunk"] == first["usage"]
        assert usage["metadata"]["native"]["permission_denials"] == [{"tool_name": "read"}]
        details = {"model_usage", "permission_denials", "deferred_tool_use", "api_error_status"}
        assert details.isdisjoint(usage["metadata"])
        (end,) = [event for event in first["events"] if event["chunk_type"] == "reply_end"]
        assert end is first["events"][-1]
        assert end["session_id"] == end["chunk"]["session_id"] == session
        assert "error" not in end["metadata"]
        resumed = await wrapper.reply("second", resume=session)
        cwd = str(wrapper.paths.workspace / "notes")
        assert seen == [("first", session, None, cwd), ("second", None, session, cwd)]

        path = await wrapper.get_session_path(session)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"type":"user"}\n')
        child = str(uuid4())
        with patch.object(wrapper, "_build_options", wraps=wrapper._build_options) as build:
            forked = await wrapper.reply("fork", continue_conversation=True, fork_session=True, session_id=child)
        build.assert_called_once()
        assert seen[-1] == ("fork", child, session, cwd)
        for reply, target in ((first, session), (resumed, session), (forked, child)):
            assert reply["session_id"] == target
            assert {event["session_id"] for event in reply["events"]} == {target}


async def test_agentscope_iteration_limit_is_reported_only_at_reply_end(make_app):
    components = {"agent_wrapper": {"default": {"react_config": {"max_iters": 0}}}}
    async with make_app("default_as", components=components) as app:
        wrapper = await app.component("agent_wrapper")
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=2))
        usage = ChatUsage(input_tokens=2, output_tokens=1, time=0)
        model.return_value = ChatResponse(content=[TextBlock(text="partial")], is_last=True, usage=usage)
        wrapper.as_llm.model = model
        reply = await wrapper.reply("hello")

    *events, end = [chunk async for chunk in replay_reply(reply)]
    assert all(chunk.chunk_type != "error" for chunk in events)
    assert end.chunk_type == "reply_end" and end.status == reply["status"] == "failed"
    assert end.metadata["native"]["finished_reason"] == "exceed_max_iters"
    assert reply["usage"]["total_tokens"] == 3
    assert end.chunk["status"] == "failed"


@pytest.mark.parametrize(
    "reason, message_reason, status",
    [
        (None, None, "waiting"),
        ("interrupted", "interrupted", "interrupted"),
        ("exceed_max_iters", "completed", "failed"),
        ("error", "completed", "failed"),
    ],
)
async def test_agentscope_reply_end_keeps_the_native_snapshot(make_app, monkeypatch, reason, message_reason, status):
    from agentscope.agent import Agent
    from agentscope.event import ReplyEndEvent
    from agentscope.message import Msg

    async def respond(self, inputs, *, yield_final_msg):
        if reason:
            detail = {"message": "provider failed"} if reason == "error" else None
            event = ReplyEndEvent(
                session_id=self.state.session_id, reply_id="turn", finished_reason=reason, error=detail
            )
            yield event
            event.metadata["late"] = True
        yield Msg(name="agent", role="assistant", content=[], id="message", finished_reason=message_reason)

    monkeypatch.setattr(Agent, "reply_stream", respond)
    async with make_app("default_as") as app:
        wrapper = await app.component("agent_wrapper")
        wrapper.as_llm.model = AsyncMock(model="test", context_size=200000)
        reply = await wrapper.reply("hello")
    (end,) = reply["events"]
    assert end["chunk_type"] == "reply_end"
    assert end["status"] == status
    assert reply["raw"]["message"]["finished_reason"] == message_reason
    if reason == "error":
        assert reply["error"] == "provider failed"
    if reason:
        assert end["turn_id"] == end["message_id"] == "turn"
        assert end["metadata"]["native"]["metadata"] == {}
    else:
        assert end["turn_id"] == "message" and end["message_id"] is None
        assert end["metadata"] == {}


async def test_agentscope_reports_save_failure_and_keeps_previous_state(make_app):
    options = {"agent_wrapper": {"default": {"session_max_bytes": 4096}}}
    async with make_app("default_as", components=options) as app:
        wrapper = await app.component("agent_wrapper")
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text="answer")], is_last=True)
        wrapper.as_llm.model = model
        session_id = await wrapper.create_session()
        path = await wrapper.get_session_path(session_id)
        before = path.read_bytes()
        reply = await wrapper.reply("x" * 5000, resume=session_id)
        assert reply["status"] == "failed" and "4096" in reply["error"]
        assert reply["result"] == "answer"
        assert path.read_bytes() == before

        assert await collect_reply(replay_reply(reply)) == reply
        chunk = AgentChunk.model_validate(reply["events"][-1])
        assert chunk.chunk_type == "reply_end"
        assert chunk.status == chunk.chunk["status"] == "failed"
        assert chunk.chunk["error"] == reply["error"]
        assert chunk.metadata["native"]["finished_reason"] == "completed"
        assert "error" not in chunk.metadata and "finished_reason" not in chunk.metadata
        assert chunk.chunk["error"] == reply["error"]


async def test_agentscope_wrappers_own_their_sessions(make_app):
    wrappers = {
        "default": {"session_max_bytes": 8192, "session_retention_days": 1},
        "second": {"backend": "agentscope", "session_max_bytes": 4096},
    }
    async with make_app("default_as", components={"agent_wrapper": wrappers}) as app:
        first = await app.component("agent_wrapper")
        second = await app.component("agent_wrapper", "second")
        assert first._sessions.files.max_bytes == 8192
        assert second._sessions.files.max_bytes == 4096

        session = await first.create_session()
        with pytest.raises(PermissionError):
            await second.create_session(resume=session, fork_session=True)
        await second.create_session(session_id=session)
        first_path = await first.get_session_path(session)
        second_path = await second.get_session_path(session)
        assert first_path != second_path

        for path in (first_path, second_path):
            os.utime(path, (1, 1))
        first._cleanup_expired_sessions()
        assert not first_path.exists()
        assert await second.create_session(resume=session) == session


@pytest.mark.parametrize(
    ("section", "key"), [("credential", "api_keey"), ("parameters", "temperaturee"), ("parameters", "temperature")]
)
def test_agentscope_validates_provider_fields_before_first_call(make_app, section, key):
    options = {"as_llm": {"default": {section: {key: "sensitive-value"}}}}
    with pytest.raises(ValueError, match=key) as error:
        make_app("default_as", components=options)
    assert "sensitive-value" not in str(error.value)


@pytest.mark.parametrize("section", ["model_config", "context_config", "react_config"])
def test_agentscope_validates_nested_agent_settings(make_app, section):
    options = {"agent_wrapper": {"default": {section: {"max_iterz": 1}}}}
    with pytest.raises(ValueError, match="max_iterz"):
        make_app("default_as", components=options)


@pytest.mark.parametrize("preset", ["default_as", "default_cc"])
async def test_native_sessions_are_owned_by_the_creating_caller(make_app, preset, monkeypatch):
    async with make_app(preset) as app:
        wrapper = await app.component("agent_wrapper")
        if isinstance(wrapper, CcAgentWrapper):

            async def seed(options):
                path = await wrapper.get_session_path(options.session_id)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"type":"user"}\n')

            monkeypatch.setattr(wrapper, "_seed_session", seed)
        session = await wrapper.create_session()

    async with make_app(preset) as app:
        wrapper = await app.component("agent_wrapper")
        token = current_caller.set(Caller("other", "ws"))
        try:
            with pytest.raises(PermissionError):
                await wrapper.reply("hello", resume=session)
            with pytest.raises(PermissionError):
                await wrapper.create_session(resume=session, fork_session=True)
            with pytest.raises(PermissionError):
                await wrapper.get_session_path(session)
        finally:
            current_caller.reset(token)
        assert (await wrapper.get_session_path(session)).is_file()


async def test_job_tool_callback_expires_on_stream_close(make_app, monkeypatch):
    async with make_app("default") as app:
        wrapper = bind_component(app, CodexAgentWrapper(settings={"job_tools": ["version"]}))
        bound = []

        async def produce(inputs, **options):
            bound.extend(options["bound_tools"])
            yield AgentChunk(chunk_type="reply_start", event="start")

        monkeypatch.setattr(wrapper, "_reply_stream", produce)
        async with aclosing(wrapper.reply_stream("hello")) as stream:
            await anext(stream)
            result = await bound[0].invoke({})
            assert result.success
        with pytest.raises(PermissionError, match="expired"):
            await bound[0].invoke({})
