"""Agent events preserve native block identity and final outcomes."""

import pytest
from reme_app.components.agent_wrapper.claude_code.events import (
    message_content_to_chunks,
    raw_event_to_chunk,
)
from reme_app.components.agent_wrapper.codex.events import (
    event_to_chunks,
)
from reme_app.schema.agent import AgentChunk, TokenUsage, collect_reply, replay_reply, reply_outcome


def test_codex_turn_projects_serialized_items_without_copying_native_metadata():
    items = [
        {"type": "userMessage", "id": "user", "content": []},
        {"type": "reasoning", "id": "r", "summary": ["summary"], "content": ["thought"]},
        {"type": "agentMessage", "id": "a", "text": "ok", "phase": "final_answer"},
        {"type": "commandExecution", "id": "cmd", "status": "completed", "exitCode": 1},
    ]
    turn = {"id": "t", "items": items, "status": "completed", "error": None, "durationMs": 5}
    event = {"method": "turn/completed", "payload": {"threadId": "s", "turn": turn}}
    chunks = event_to_chunks(event, "s", "t")
    assert [chunk.block_id for chunk in chunks] == ["r:summary:0", "r:content:0", "a", "cmd"]
    assert [chunk.chunk for chunk in chunks[:3]] == ["summary", "thought", "ok"]
    assert chunks[2].metadata["phase"] == "final_answer"
    assert chunks[3].status == "failed" and chunks[3].chunk == items[3]
    assert all("native" not in chunk.metadata for chunk in chunks)


@pytest.mark.parametrize(
    ("phase", "decision", "status"),
    [
        ("started", "inProgress", "running"),
        ("completed", "approved", "completed"),
        ("completed", "denied", "failed"),
        ("completed", "timedOut", "failed"),
        ("completed", "aborted", "interrupted"),
        ("completed", "unknown", None),
    ],
)
def test_codex_display_changes_leave_the_native_review_intact(phase, decision, status):
    payload = {
        "reviewId": "review",
        "turnId": "turn",
        "action": {"type": "command", "command": "version"},
        "review": {"status": decision},
        "decisionSource": "agent",
    }
    event = {"method": f"item/autoApprovalReview/{phase}", "payload": payload}
    (chunk,) = event_to_chunks(event, "session", "turn")
    assert chunk.status == status and chunk.turn_id == payload["turnId"]
    assert "turn_id" not in chunk.metadata
    chunk.metadata["review"]["status"] = "hidden"
    assert payload["review"]["status"] == decision


def test_codex_failure_belongs_to_the_same_turn_as_its_items():
    turn = {
        "id": "turn",
        "status": "failed",
        "items": [{"type": "agentMessage", "id": "answer", "text": "partial"}],
        "error": {"message": "stopped"},
    }
    event = {"method": "turn/completed", "payload": {"threadId": "session", "turn": turn}}
    answer, error = event_to_chunks(event, "session", "turn")
    assert (answer.chunk, error.chunk) == ("partial", "stopped")
    assert (answer.session_id, answer.turn_id) == (error.session_id, error.turn_id) == ("session", "turn")


def test_codex_usage_snapshot_is_scoped_to_the_turn():
    from openai_codex.types import ThreadTokenUsageUpdatedNotification

    total = dict(input_tokens=17, output_tokens=5, cached_input_tokens=2, reasoning_output_tokens=1, total_tokens=22)
    last = dict(total, input_tokens=4, output_tokens=1, total_tokens=5)
    payload = ThreadTokenUsageUpdatedNotification.model_validate(
        {"thread_id": "session", "turn_id": "turn", "token_usage": {"last": last, "total": total}},
    )
    event = {"method": "thread/tokenUsage/updated", "payload": payload.model_dump(mode="json", by_alias=True)}
    assert event_to_chunks(event, "session", "turn") == []

    usage = TokenUsage(input_tokens=7, output_tokens=3)
    (snapshot,) = event_to_chunks(event, "session", "turn", usage=usage)
    assert (snapshot.session_id, snapshot.turn_id, snapshot.block_id) == ("session", "turn", "usage:turn")
    assert (snapshot.chunk_type, snapshot.event) == ("usage", "end")
    assert (snapshot.input_tokens, snapshot.output_tokens) == (7, 3)
    assert snapshot.chunk == usage.model_dump()
    assert "usage" not in snapshot.metadata
    assert "native" not in snapshot.metadata  # The wrapper attaches the complete notification once.


def test_agentscope_block_payloads_preserve_empty_text_and_tool_data():
    from agentscope.event import (
        TextBlockEndEvent,
        ToolResultDataDeltaEvent,
        ToolResultEndEvent,
    )
    from reme_app.components.agent_wrapper.agentscope.events import event_to_chunk as convert

    end = convert(TextBlockEndEvent(reply_id="r", block_id="b", text=""))
    assert (end.chunk_type, end.event, end.block_id, end.chunk) == ("content", "end", "b", "")
    event = ToolResultDataDeltaEvent(
        reply_id="r", tool_call_id="t", media_type="image/png", url="https://example.org/x"
    )
    data = convert(event)
    assert (data.chunk_type, data.event, data.chunk) == ("tool_result", "delta", {"url": event.url})
    assert data.metadata["native"] == event.model_dump(mode="json")
    result = convert(ToolResultEndEvent(reply_id="r", tool_call_id="t", state="denied"))
    assert result.status == "failed" and result.tool_call_id == data.tool_call_id == "t"
    assert result.chunk is None and result.turn_id == result.message_id == "r"


def test_claude_message_delta_only_reports_observed_counters():
    delta = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}
    event = raw_event_to_chunk(delta, block_states={})
    assert event.chunk_type == "data" and event.metadata["stop_reason"] == "end_turn"
    event = raw_event_to_chunk({**delta, "usage": {"output_tokens": 0}}, block_states={})
    assert event.chunk_type == "usage"
    assert event.chunk == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def test_claude_completed_blocks_follow_message_role_and_visible_calls():
    import claude_agent_sdk as sdk

    visible = set()

    def chunks(msg):
        return message_content_to_chunks(msg, visible_tool_call_ids=visible, message_id="m")

    text = sdk.TextBlock(text="hello")
    call = sdk.ToolUseBlock(id="tool", name="version", input={})
    assert chunks(sdk.UserMessage(content="echo")) == []
    assert chunks(sdk.UserMessage(content=[text, call])) == []
    assert not visible

    reply, tool = chunks(sdk.AssistantMessage(model="test", content=[text, call]))
    assert (reply.block_id, reply.chunk) == ("m:0", "hello")
    assert visible == {tool.tool_call_id} == {"tool"}

    hidden = sdk.ToolResultBlock(tool_use_id="other", content="hidden")
    shown = sdk.ToolResultBlock(tool_use_id="tool", content="ok")
    (result,) = chunks(sdk.UserMessage(content=[text, hidden, shown]))
    assert result.tool_call_id == tool.tool_call_id and result.chunk["content"] == "ok"


def test_claude_block_identity_is_preserved():
    blocks = {}
    start = {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": "A"}}
    delta = {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "B"}}
    first = raw_event_to_chunk(start, block_states=blocks, message_id="message")
    second = raw_event_to_chunk(delta, block_states=blocks, message_id="message")
    assert first.block_id == second.block_id and second.chunk == "B"
    assert "native" not in first.metadata and "native" not in second.metadata

    end = raw_event_to_chunk({"type": "content_block_stop", "index": 1}, block_states=blocks, message_id="message")
    assert end.block_id == first.block_id and end.event == "end"
    assert not blocks
    late = raw_event_to_chunk(delta, block_states=blocks, message_id="message")
    assert late.chunk == delta and late.metadata["visibility"] == "diagnostic"

    raw_event_to_chunk(start, block_states=blocks, message_id="message")
    raw_event_to_chunk({"type": "message_start"}, block_states=blocks, message_id="next")
    assert not blocks


def test_claude_unknown_event_preserves_non_block_index():
    raw = {"type": "unknown", "index": {"nested": 1}}
    chunk = raw_event_to_chunk(raw, block_states={})
    assert chunk.chunk == raw and chunk.metadata["visibility"] == "diagnostic"


async def test_collect_reply_captures_outcome_before_callback_edits():
    from reme_app.components.agent_wrapper import BaseAgentWrapper

    outcome = BaseAgentWrapper._reply_result(session_id="s", result="ok", raw={"usage": {"input": 7}})

    async def stream():
        yield BaseAgentWrapper._reply_end(outcome, "t")

    async def redact(chunk):
        chunk.chunk["result"] = "hidden"
        chunk.chunk["raw"]["usage"].clear()

    reply = await collect_reply(stream(), redact)
    assert reply["result"] == "ok" and reply["raw"] == {"usage": {"input": 7}}
    assert await collect_reply(replay_reply(reply)) == reply
    reply["raw"].clear()
    assert reply["events"][-1]["chunk"]["raw"] == {"usage": {"input": 7}}


async def test_reply_end_requires_one_matching_outcome():
    from reme_app.components.agent_wrapper import BaseAgentWrapper

    outcome = BaseAgentWrapper._reply_result(session_id="s", result="ok", raw={"native": 1})
    assert "events" not in outcome
    terminal = BaseAgentWrapper._reply_end(outcome, "t")

    async def stream(*chunks):
        for chunk in chunks:
            yield chunk

    content = AgentChunk(chunk="ok")
    reply = await collect_reply(stream(content, terminal))
    events = [content.model_dump(mode="json"), terminal.model_dump(mode="json")]
    assert reply == {**outcome, "events": events}
    assert events[-1]["chunk"] == outcome
    assert await collect_reply(replay_reply(reply)) == reply
    with pytest.raises(ValueError, match="without a reply_end"):
        await collect_reply(stream(content))
    done = AgentChunk(chunk_type="done")
    transported = await collect_reply(stream(content, terminal, done))
    assert transported == {**outcome, "events": [*events, done.model_dump(mode="json")]}
    assert await collect_reply(replay_reply(transported)) == transported
    for invalid_stream in (
        (terminal, terminal),
        (terminal, content),
        (terminal, done, content),
        (terminal, done, done),
        (done, terminal),
    ):
        with pytest.raises(ValueError, match="reply_end"):
            await collect_reply(stream(*invalid_stream))
    with pytest.raises(ValueError, match="reply_end"):
        await collect_reply(stream(terminal.model_copy(update={"event": "delta"})))
    for invalid in (
        None,
        {"status": "completed"},
        {**outcome, "events": []},
        {**outcome, "session_id": "other"},
        {**outcome, "status": "failed"},
    ):
        chunk = terminal.model_copy(update={"chunk": invalid})
        with pytest.raises(ValueError, match="reply_end"):
            await collect_reply(stream(chunk))
        with pytest.raises(ValueError, match="reply_end"):
            reply_outcome(chunk)


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "running"},
        {"session_id": None},
        {"result": 42},
        {"usage": {"input_tokens": True}},
        {"error": ["failed"]},
        {"raw": []},
    ],
)
def test_reply_end_validates_matching_fields_against_outcome_schema(fields):
    from reme_app.components.agent_wrapper import BaseAgentWrapper

    outcome = BaseAgentWrapper._reply_result(session_id="s", result="ok", raw={})
    chunk = BaseAgentWrapper._reply_end({**outcome, **fields}, "t")
    with pytest.raises(ValueError, match="reply_end"):
        reply_outcome(chunk)


def test_done_is_a_marker_without_content():
    assert "done" not in AgentChunk().model_dump()
    with pytest.raises(ValueError):
        AgentChunk(chunk="tail", done=True)
    with pytest.raises(ValueError, match="content"):
        AgentChunk(chunk_type="done", chunk="tail")


@pytest.mark.parametrize("provider", ["openai_response", "anthropic"])
async def test_hosted_search_is_local_to_a_turn(provider, monkeypatch):
    from agentscope.model import ChatModelBase, ChatResponse
    from reme_app import Application
    from reme_app.components.agent_wrapper.agentscope.events import search_chunks

    async def respond(model, messages, tools, tool_choice, **kwargs):
        declared, _ = model._format_tools(tools, tool_choice)
        if declared:
            assert declared == [model.search_tool]
            item = (
                {"type": "web_search_call", "id": "search"}
                if provider == "openai_response"
                else {"type": "server_tool_use", "name": "web_search", "id": "search"}
            )
            model._report(item, started=True)
            model._report(item)
            model._capture.output = [item]
        return ChatResponse(content=[], is_last=True)

    monkeypatch.setattr(ChatModelBase, "__call__", respond)
    binding = {"backend": provider, "settings": {"model": "test", "credential": {"api_key": "test"}}}
    async with Application(components={"as_llm": {"default": binding}}) as app:
        model = (await app.component("as_llm")).model
        turn = model.for_turn(["web_search"], None)
        reply = await turn([])
        assert reply.content[0].search_protocol == turn.protocol
        chunks = list(search_chunks(turn.search_events, "session", "turn"))
        assert sum(chunk.tool_call_id == "search" and chunk.event == "start" for chunk in chunks) == 1
        assert not (await model.for_turn([], None)([])).content
        assert model.search_events is None
