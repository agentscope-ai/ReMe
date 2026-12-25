"""Session calls respect the agent wrapper configuration."""

import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from agentscope.message import TextBlock
from agentscope.model import ChatResponse, ChatUsage, FinishedReason, StructuredResponse
from pydantic import BaseModel

from reme.components.agent.agent_wrapper import AsAgentWrapper, CcAgentWrapper, CodexAgentWrapper
from reme.components.client.base import display_chunk
from reme.core.context import RuntimeContext
from reme.core.job_scope import agent_tools, service_tool_scope
from reme.schema import StreamChunk, TokenUsage, collect_reply, replay_reply


@pytest.mark.asyncio
@pytest.mark.parametrize("preset", ["default", "default_as", "default_cc"])
async def test_session_calls_reject_wrapper_overrides(make_app, preset):
    async with make_app(preset) as app:
        agent = app.context.components["agent_wrapper"]["default"]
        for key in (
            "cwd",
            "base_system_prompt",
            "system_prompt",
            "skills",
            "base_instructions",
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
    agent = wrapper(app_context=make_app().context, output_schema=default.copy())
    assert agent._session_options({"output_schema": Answer})["output_schema"] == Answer.model_json_schema()
    assert agent._session_options({"output_schema": None})["output_schema"] is None
    with pytest.raises(TypeError, match="output_schema"):
        agent._session_options({"output_schema": Answer(text="example")})
    assert agent._session_options({})["output_schema"] == default


@pytest.mark.asyncio
async def test_agentscope_skips_persistence_only_for_background_batches(make_app):
    async with make_app("default_as") as app:
        agent = app.context.components["agent_wrapper"]["default"]
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text="synthetic evidence")], is_last=True)
        agent.as_llm.model = model
        token = agent_tools.set(app.context.components["context_agent"]["auto_memory"])
        try:
            batch = await agent.reply("one shot")
        finally:
            agent_tools.reset(token)
        assert batch["status"] == "completed"
        assert not (await agent.get_session_path(batch["session_id"])).exists()
        user = await agent.reply("save this")
        assert (await agent.get_session_path(user["session_id"])).exists()
        assert (await agent.reply("follow up", resume=user["session_id"]))["session_id"] == user["session_id"]


@pytest.mark.asyncio
async def test_agentscope_resume_uses_current_wrapper_settings(make_app):
    def configured(prompt, job):
        wrapper = {"base_system_prompt": prompt, "job_tools": [job]}
        return make_app("default_as", components={"agent_wrapper": {"default": wrapper}})

    async with configured("Initial prompt", "version") as app:
        session = await app.context.components["agent_wrapper"]["default"].create_session()

    async with configured("Updated prompt", "help") as app:
        agent = app.context.components["agent_wrapper"]["default"]
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text="ok")], is_last=True)
        agent.as_llm.model = model
        reply = await agent.reply("hello", resume=session)
        assert reply["status"] == "completed"
        request = model.await_args.kwargs
        assert "Updated prompt" in request["messages"][0].content[0].text
        assert [tool["function"]["name"] for tool in request["tools"]] == ["reme_help"]


@pytest.mark.asyncio
async def test_codex_context_session_uses_its_owner_for_lookup_and_cleanup(make_app, monkeypatch):
    @asynccontextmanager
    async def failing_thread(*args, **kwargs):
        yield SimpleNamespace(id="pending")
        raise OSError("session cleanup failed")

    async with make_app("default") as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        isolated = SimpleNamespace(
            thread=failing_thread,
            release_session=AsyncMock(),
            get_session_path=AsyncMock(return_value=None),
        )
        monkeypatch.setattr(wrapper.app_server, "for_context", lambda: isolated)
        ordinary = AsyncMock(side_effect=AssertionError("used ordinary Codex home"))
        monkeypatch.setattr(wrapper.app_server, "_get_client", ordinary)

        token = agent_tools.set(app.context.components["context_agent"]["auto_memory"])
        try:
            assert await wrapper.get_session_path("ephemeral") is None
            with pytest.raises(OSError, match="session cleanup failed"):
                await wrapper.create_session()
        finally:
            agent_tools.reset(token)
        isolated.get_session_path.assert_awaited_once_with("ephemeral")
        isolated.release_session.assert_awaited_once_with("pending")


@pytest.mark.asyncio
async def test_codex_resume_keeps_native_instructions_and_rechecks_access(make_app):
    async with make_app("default") as app:
        agent = CodexAgentWrapper(app_context=app.context, base_system_prompt="Reader", job_tools=["shell"])
        options = agent._session_options({"resume": "existing"})
        thread = agent._thread_options(options)
        assert "base_instructions" not in thread and "developer_instructions" not in thread
        assert [job.name for job in agent._bound_tools(options)] == ["shell"]
        with service_tool_scope([]), pytest.raises(ValueError, match="unavailable"):
            agent._bound_tools(options)


@pytest.mark.parametrize("option", ["base_system_promt", "job_tool", "native_tool", "project_path"])
def test_unknown_wrapper_options_are_rejected(make_app, option):
    for cls in (AsAgentWrapper, CcAgentWrapper, CodexAgentWrapper):
        with pytest.raises(TypeError, match=option):
            cls(app_context=make_app().context, **{option: "test"})


@pytest.mark.parametrize("wrapper", [AsAgentWrapper, CcAgentWrapper, CodexAgentWrapper])
def test_wrapper_working_directory(make_app, tmp_path, wrapper):
    context = make_app().context
    workspace = tmp_path / "workspace"
    assert wrapper(app_context=context).cwd == workspace
    assert wrapper(app_context=context, cwd="notes").cwd == workspace / "notes"
    assert wrapper(app_context=context, cwd=tmp_path).cwd == tmp_path


def test_codex_rollout_only_defers_an_unfinished_tail(tmp_path):
    from reme.components.agent.codex_app_server.rollout_records import RolloutRecordError, read_records
    from reme.components.agent.codex_app_server.tool_config import saved_dynamic_tools

    path = tmp_path / "rollout.jsonl"
    header = {"type": "session_meta", "payload": {"name": "中文"}}
    complete = b"\n\0" + json.dumps(header, ensure_ascii=False).encode("utf-8") + b"\n"
    path.write_bytes(complete + b'{"incomplete"')
    assert list(read_records(path, "session")) == [header]

    path.write_bytes(complete + b'{"incomplete"\n')
    assert saved_dynamic_tools(path, "session") == []
    with pytest.raises(RolloutRecordError, match=f"line=3 offset={len(complete)}"):
        list(read_records(path, "session"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options,count,error",
    [({"enabled": False}, 1, ValueError), ({"exposure": "http"}, 1, TypeError), ({}, 2, ValueError)],
)
async def test_codex_rejects_invalid_tools_before_connecting(make_app, monkeypatch, options, count, error):
    from reme.components.agent.codex_app_server.sdk import SdkCodexAppServer

    job = make_app(jobs={"version": options}).context.jobs["version"]
    server = SdkCodexAppServer()
    client = AsyncMock(side_effect=AssertionError("unexpected Codex connection"))
    monkeypatch.setattr(server, "_get_client", client)
    with pytest.raises(error, match="job_tools|Duplicate Codex tool"):
        async with server.thread(jobs=[job] * count):
            pytest.fail("invalid tool reached a thread")
    client.assert_not_awaited()
    assert not server.is_started


@pytest.mark.asyncio
async def test_codex_usage_uses_the_verified_session_path(tmp_path, monkeypatch):
    from reme.components.agent.codex_app_server.sdk import SdkCodexAppServer, _ThreadState

    home = tmp_path / "home"
    home.mkdir()
    path = home / "rollout.jsonl"
    usage = {"input_tokens": 7, "output_tokens": 3}
    payload = {"type": "token_count", "info": {"total_token_usage": usage}}
    path.write_text(json.dumps({"type": "event_msg", "payload": payload}), encoding="utf-8")

    async with SdkCodexAppServer(codex_home=home) as server:
        client = AsyncMock()
        monkeypatch.setattr(server, "_get_client", client)
        read = client.return_value._client.thread_read
        server._threads["session"] = _ThreadState()
        read.return_value.thread.path = str(tmp_path / "outside.jsonl")
        with pytest.raises(ValueError, match="outside"):
            await server.token_usage("session")

        read.return_value.thread.path = str(path)
        assert await server.token_usage("session") == TokenUsage(**usage)
        server._threads["temporary"] = _ThreadState(ephemeral=True)
        assert await server.token_usage("temporary") == TokenUsage()
        assert read.await_count == 2


def test_token_usage_uses_only_native_input_and_output_counters():
    from agentscope.message import Usage

    native = Usage(input_tokens=7, output_tokens=3, cache_input_tokens=2)
    usage = TokenUsage.from_provider(native)
    assert usage.model_dump() == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    assert TokenUsage.from_provider({"prompt_tokens": 7, "completion_tokens": 3}) == TokenUsage()


def test_token_usage_total_tracks_current_counters():
    usage = TokenUsage.from_provider({"output_tokens": 3, "total_tokens": 10})
    assert usage.total_tokens == 3
    usage.input_tokens = 5
    assert usage.total_tokens == usage.model_dump()["total_tokens"] == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("preset", ["default_cc", "default_as"])
async def test_file_session_ids_are_validated_before_opening_a_client(make_app, preset):
    async with make_app(preset) as app:
        agent = app.context.components["agent_wrapper"]["default"]
        source = str(uuid4())
        with pytest.raises(ValueError, match="requires resume"):
            await agent.create_session(fork_session=True)
        with pytest.raises(ValueError, match="different session_id"):
            await agent.create_session(resume=source, fork_session=True, session_id=source.upper())
        with pytest.raises(ValueError, match="valid UUID"):
            await agent.create_session(session_id="../outside")


@pytest.mark.asyncio
@pytest.mark.parametrize("close_early", [False, True])
async def test_agentscope_usage_snapshot_matches_recorded_tokens(make_app, close_early):
    async with make_app("default_as") as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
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
        assert snapshot.chunk == app.context.metadata["agent.usage"][wrapper.name] == expected
        assert (snapshot.input_tokens, snapshot.output_tokens) == (7, 3)
        assert snapshot.turn_id == snapshot.message_id == snapshot.metadata["native"]["reply_id"]
        assert snapshot.metadata["native"]["cache_input_tokens"] == 2
        assert "usage" not in snapshot.metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,text", [("content_filter", ""), ("content_filter", "partial"), ("completed", "")])
async def test_agentscope_filtered_model_call_overrides_completed_reply(make_app, reason, text):
    async with make_app("default_as") as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text=text)], is_last=True, finished_reason=reason)
        wrapper.as_llm.model = model
        reply = await wrapper.reply("hello")
        assert reply["result"] == text
        assert reply["status"] == ("failed" if reason == "content_filter" else "completed")
        assert reply["events"][-1]["metadata"]["native"]["finished_reason"] == "completed"
        if reason == "content_filter":
            assert "content_filter" in reply["error"]


@pytest.mark.asyncio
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
        wrapper = app.context.components["agent_wrapper"]["default"]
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
        assert reply["usage"] == app.context.metadata["agent.usage"][wrapper.name]
        assert reply["usage"]["total_tokens"] == 20
        if status == "failed":
            assert reason in reply["error"]


@pytest.mark.asyncio
async def test_agentscope_native_fork_is_independent(make_app):
    async with make_app("default_as") as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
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


@pytest.mark.asyncio
async def test_claude_rejects_non_text_before_creating_a_session(make_app):
    wrapper = CcAgentWrapper(app_context=make_app().context, job_tools=[])
    with pytest.raises(NotImplementedError, match="Only string input"):
        await wrapper.reply(["hello"])
    assert not wrapper.session_path.exists()


@pytest.mark.asyncio
async def test_claude_session_locks_survive_wrapper_replacement(make_app):
    from reme.components.agent.agent_wrapper.claude_code import wrapper as claude

    with patch.object(claude, "CcSessions", wraps=claude.CcSessions) as store:
        app = make_app("default_cc")
        first = app.context.components["agent_wrapper"]["default"]
        peer = CcAgentWrapper(app_context=app.context, cwd="other")
        session_id = str(uuid4())
        lock = first._sessions.lease(session_id)
        async with lock:
            replacement = await app.replace_component("agent_wrapper", "default", config={"backend": "claude_code"})
            assert peer._sessions.lease(session_id) is lock
            assert replacement._sessions.lease(session_id) is lock
        store.assert_called_once()


@pytest.mark.asyncio
async def test_claude_session_conflicts_leave_the_original_intact(make_app, monkeypatch):
    wrapper = CcAgentWrapper(app_context=make_app().context, job_tools=[])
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


@pytest.mark.asyncio
async def test_claude_continue_without_a_message(make_app):
    wrapper = CcAgentWrapper(app_context=make_app().context, job_tools=[])
    session_id = str(uuid4())
    path = await wrapper.get_session_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"type":"user"}\n')
    with patch.object(wrapper, "_build_options", wraps=wrapper._build_options) as build:
        assert await wrapper.create_session(continue_conversation=True) == session_id
    build.assert_called_once()
    with pytest.raises(ValueError, match="unless fork_session=True"):
        await wrapper.create_session(continue_conversation=True, session_id=str(uuid4()))


@pytest.mark.asyncio
async def test_claude_closes_sdk_before_unlocking_on_early_exit(make_app, monkeypatch):
    from claude_agent_sdk import SystemMessage

    wrapper = CcAgentWrapper(app_context=make_app().context, job_tools=[])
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


@pytest.mark.asyncio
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
    wrapper = CcAgentWrapper(app_context=make_app().context, job_tools=[])
    reply = await wrapper.reply("test")
    assert reply["status"] == "failed" and reply["usage"] == expected
    (error,) = [event for event in reply["events"] if event["chunk_type"] == "error"]
    assert error["metadata"]["api_error_status"] == reply["raw"]["api_error_status"] == 503
    snapshots = [event["chunk"] for event in reply["events"] if event["chunk_type"] == "usage"]
    assert snapshots == ([] if expected is None else [expected])


@pytest.mark.asyncio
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
        wrapper = app.context.components["agent_wrapper"]["default"]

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
        other = CcAgentWrapper(app_context=app.context, cwd="other")
        resumed = await other.reply("second", resume=session)
        cwd = str(wrapper.workspace_path / "notes")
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


@pytest.mark.asyncio
async def test_agentscope_native_state_has_a_separate_size_budget(tmp_path):
    from agentscope.message import UserMsg
    from agentscope.permission import PermissionMode

    from reme.components.agent.agent_wrapper.agentscope.session_store import AsSessionStore
    from reme.utils.workspace_files import DEFAULT_MAX_FILE_BYTES, WorkspaceFiles

    store = AsSessionStore(tmp_path)
    session_id = str(uuid4())
    text = "x" * DEFAULT_MAX_FILE_BYTES
    async with store.open({"session_id": session_id}, PermissionMode.BYPASS) as state:
        state.context.append(UserMsg(name="user", content=text))
        await store.save(state)
    path = store.path(session_id)
    assert path.stat().st_size > DEFAULT_MAX_FILE_BYTES
    with pytest.raises(ValueError, match="bytes"):
        WorkspaceFiles(tmp_path).read(path)
    async with store.open({"resume": session_id}, PermissionMode.BYPASS) as restored:
        assert restored.context[0].get_text_content() == text


@pytest.mark.asyncio
async def test_agentscope_iteration_limit_is_reported_only_at_reply_end(make_app):
    components = {"agent_wrapper": {"default": {"react_config": {"max_iters": 0}}}}
    async with make_app("default_as", components=components) as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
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
    with pytest.raises(RuntimeError, match="exceed_max_iters"):
        display_chunk(end, {})


@pytest.mark.asyncio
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
        wrapper = app.context.components["agent_wrapper"]["default"]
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


@pytest.mark.asyncio
async def test_agentscope_reports_save_failure_and_keeps_previous_state(make_app):
    options = {"agent_wrapper": {"default": {"session_max_bytes": 4096}}}
    async with make_app("default_as", components=options) as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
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

        context = RuntimeContext(stream_queue=asyncio.Queue())
        assert await collect_reply(replay_reply(reply), context.add_stream_chunk) == reply
        assert context.stream_error == reply["error"]
        chunk = StreamChunk.model_validate(reply["events"][-1])
        assert chunk.chunk_type == "reply_end"
        assert chunk.status == chunk.chunk["status"] == "failed"
        assert chunk.chunk["error"] == reply["error"]
        assert chunk.metadata["native"]["finished_reason"] == "completed"
        assert "error" not in chunk.metadata and "finished_reason" not in chunk.metadata
        with pytest.raises(RuntimeError, match="4096"):
            display_chunk(chunk, {})


@pytest.mark.asyncio
async def test_agentscope_session_budget_follows_replacement(make_app):
    app = make_app("default_as")
    config = {"backend": "agentscope", "session_max_bytes": 8192}
    wrapper = await app.replace_component("agent_wrapper", "default", config=config)
    assert wrapper._sessions.files.max_bytes == 8192

    peers = make_app("default_as", components={"agent_wrapper": {"second": {"backend": "agentscope"}}})
    group = peers.context.components["agent_wrapper"]
    assert group["default"]._sessions is group["second"]._sessions
    with pytest.raises(ValueError, match="session_max_bytes"):
        await peers.replace_component("agent_wrapper", "second", config=config)
    assert group["default"]._sessions is group["second"]._sessions


@pytest.mark.parametrize(("section", "key"), [("credential", "api_keey"), ("parameters", "temperaturee")])
def test_agentscope_validates_provider_fields_before_first_call(make_app, section, key):
    options = {"as_llm": {"default": {section: {key: "sensitive-value"}}}}
    with pytest.raises(ValueError, match=key) as error:
        make_app("default_as", components=options)
    assert "sensitive-value" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["context", "unknown"])
async def test_agentscope_rejects_incomplete_or_unrecognized_state(tmp_path, field):
    from agentscope.permission import PermissionMode
    from reme.components.agent.agent_wrapper.agentscope.session_store import AsSessionStore

    store = AsSessionStore(tmp_path)
    session_id = str(uuid4())
    async with store.open({"session_id": session_id}, PermissionMode.BYPASS) as state:
        await store.save(state)
    path = store.path(session_id)
    data = json.loads(path.read_text())
    if field == "context":
        del data[field]
    else:
        data[field] = []
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid AgentScope session fields"):
        async with store.open({"resume": session_id}, PermissionMode.BYPASS):
            pytest.fail("Invalid session opened")
    assert json.loads(path.read_text()) == data


@pytest.mark.parametrize("section", ["model_config", "context_config", "react_config"])
def test_agentscope_validates_nested_agent_settings(make_app, section):
    options = {"agent_wrapper": {"default": {section: {"max_iterz": 1}}}}
    with pytest.raises(ValueError, match="max_iterz"):
        make_app("default_as", components=options)
