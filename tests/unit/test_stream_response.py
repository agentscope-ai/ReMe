"""Exercise HTTP framing with the client's line decoder."""

import asyncio
import json
from contextlib import aclosing, asynccontextmanager, contextmanager

import httpx
import pytest
from fastapi import FastAPI

from reme.components.agent.agent_wrapper.claude_code.events import message_content_to_chunks, raw_event_to_chunk
from reme.components.agent.agent_wrapper.codex.events import event_to_chunks
from reme.components.client.base import display_chunk
from reme.components.client.http import HttpClient, event_chunks
from reme.jobs import StreamJob
from reme.schema import StreamChunk, TokenUsage, collect_reply, replay_reply
from reme.services.http.routes import register_stream


@pytest.mark.asyncio
async def test_http_client_keeps_json_text_inside_sse_literal():
    literal = '{"answer":"literal","success":false}'
    data = f"data:{StreamChunk(chunk=literal).model_dump_json()}\n\ndata:[DONE]\n\n"

    def handle(request):
        if request.url.path == "/stream":
            return httpx.Response(200, text=data, headers={"content-type": "text/event-stream"})
        if request.url.path == "/failed":
            return httpx.Response(200, json={"answer": "refused", "success": False, "metadata": {}})
        if request.url.path == "/invalid":
            return httpx.Response(200, json={"answer": "missing status"})
        return httpx.Response(200, json={"answer": "ok", "success": True, "metadata": {}})

    client = HttpClient()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://test")
    async with client:
        assert [text async for text in client("stream")] == [literal]
        assert [text async for text in client("version")] == ["ok"]
        with pytest.raises(RuntimeError, match="refused"):
            await anext(client("failed"))
        with pytest.raises(ValueError, match="Job response"):
            async with client.job_response("invalid", {}):
                pytest.fail("invalid envelope accepted")
        with pytest.raises(ValueError, match="stream"):
            await anext(client.stream_chunks("version"))


@pytest.mark.asyncio
@pytest.mark.parametrize("mapping", [False, True])
async def test_closing_client_text_stream_closes_http_response_immediately(mapping):
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data:{"chunk":"first"}\n\n'
            yield b"data:[DONE]\n\n"

    response = httpx.Response(200, stream=Body(), headers={"content-type": "text/event-stream"})
    client = HttpClient()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response), base_url="http://test")
    async with client:
        async with aclosing(client.call_job("run", {}) if mapping else client("run")) as chunks:
            assert await anext(chunks) == "first"
            assert not response.is_closed
        assert response.is_closed


@pytest.mark.asyncio
async def test_job_arguments_can_be_named_action():
    def handle(request):
        assert request.url.path == "/run"
        assert json.loads(request.content) == {"action": "keep"}
        data = f"data:{StreamChunk(chunk='ok').model_dump_json()}\n\ndata:[DONE]\n\n"
        return httpx.Response(200, text=data, headers={"content-type": "text/event-stream"})

    client = HttpClient()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://test")
    async with client:
        assert [text async for text in client("run", action="keep")] == ["ok"]
        chunks = [chunk async for chunk in client.stream_chunks("run", action="keep")]
        assert [chunk.chunk_type for chunk in chunks] == ["content", "done"]


@pytest.mark.asyncio
async def test_unicode_separators_and_single_done():
    text = "中文\u0085next\u2028line\u2029paragraph"

    class Producer(StreamJob):
        async def __call__(self, stream_queue, **kwargs):
            await stream_queue.put(StreamChunk(chunk=text))
            await stream_queue.put(StreamChunk(chunk_type="done"))

    api = FastAPI()
    job = Producer(name="stream")
    register_stream(api, job, {job.name}, {})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        response = await client.post("/stream", json={})
        response.raise_for_status()
        data = [line[5:] async for line in response.aiter_lines() if line.startswith("data:")]
    assert StreamChunk.model_validate_json(data[0]).chunk == text
    assert data[1:] == ["[DONE]"]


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
    from agentscope.event import TextBlockEndEvent, ToolResultDataDeltaEvent, ToolResultEndEvent

    from reme.components.agent.agent_wrapper import AsAgentWrapper

    convert = AsAgentWrapper._event_to_chunk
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


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", ["", "progress", "error"])
async def test_stream_reports_failed_response_once(partial):
    class Producer(StreamJob):
        async def _run_steps(self, context):
            if partial == "progress":
                await context.add_stream_chunk(StreamChunk(chunk="working"))
            elif partial == "error":
                await context.add_stream_chunk(StreamChunk(chunk_type="error", chunk="failed"))
            context.response.success = False
            context.response.answer = "failed" if partial else ""

    async with Producer(stream_queue_size=1).stream() as chunks:
        events = [chunk async for chunk in chunks]
    assert [chunk.chunk_type for chunk in events[-2:]] == ["error", "done"]
    assert len(events) == (3 if partial == "progress" else 2)
    assert events[-2].chunk


@pytest.mark.asyncio
async def test_a_producer_that_stops_without_done_fails():
    class Producer(StreamJob):
        async def __call__(self, stream_queue, **kwargs):
            await stream_queue.put(StreamChunk(chunk="progress"))

    async with Producer().stream() as chunks:
        assert (await anext(chunks)).chunk == "progress"
        with pytest.raises(RuntimeError, match="without DONE"):
            await anext(chunks)


@contextmanager
def no_unhandled_task_errors():
    loop = asyncio.get_running_loop()
    errors = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: errors.append(context["message"]))
    try:
        yield
    finally:
        loop.set_exception_handler(previous)
    assert not errors


@pytest.mark.asyncio
async def test_stream_joins_a_failed_producer_before_the_first_read():
    class Producer(StreamJob):
        async def __call__(self, **kwargs):
            raise ValueError("startup failed")

    with no_unhandled_task_errors():
        async with Producer().stream():
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_http_disconnect_joins_a_read_that_failed_during_a_heartbeat(monkeypatch):
    from reme.schema import Request

    release, failed = asyncio.Event(), asyncio.Event()

    class Producer(StreamJob):
        @asynccontextmanager
        async def stream(self, **kwargs):
            async def events():
                yield StreamChunk(chunk="progress")
                await release.wait()
                failed.set()
                raise ValueError("late failure")

            yield events()

    monkeypatch.setattr("reme.services.http.routes._SSE_HEARTBEAT_INTERVAL", 0.01)
    api = FastAPI()
    register_stream(api, Producer(name="stream"), {"stream"}, {})
    body = (await api.routes[-1].endpoint(Request())).body_iterator
    with no_unhandled_task_errors():
        async with asyncio.timeout(5), aclosing(body):
            assert (await anext(body)).startswith(b":")
            assert (await anext(body)).startswith(b"data:")
            assert (await anext(body)).startswith(b":")
            release.set()
            await failed.wait()


@pytest.mark.asyncio
async def test_closing_a_bounded_stream_joins_its_producer():
    closed = asyncio.Event()

    class Producer(StreamJob):
        async def _run_steps(self, context):
            try:
                while True:
                    await context.add_stream_chunk(StreamChunk(chunk="progress"))
            finally:
                closed.set()

    async with asyncio.timeout(5):
        async with Producer(stream_queue_size=1).stream() as chunks:
            assert (await anext(chunks)).chunk == "progress"
        assert closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", ["", 'data:{"chunk_type":"done"}'])
async def test_http_stream_requires_the_wire_sentinel(tail):
    async def lines():
        yield 'data:{"chunk":"progress"}'
        yield tail

    with pytest.raises(RuntimeError, match="DONE"):
        async for _ in event_chunks(lines()):
            pass


@pytest.mark.asyncio
async def test_collect_reply_captures_outcome_before_callback_edits():
    from reme.components.agent.agent_wrapper import BaseAgentWrapper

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


@pytest.mark.asyncio
async def test_reply_end_requires_one_matching_outcome():
    from reme.components.agent.agent_wrapper import BaseAgentWrapper

    outcome = BaseAgentWrapper._reply_result(session_id="s", result="ok", raw={"native": 1})
    assert "events" not in outcome
    terminal = BaseAgentWrapper._reply_end(outcome, "t")

    async def stream(*chunks):
        for chunk in chunks:
            yield chunk

    content = StreamChunk(chunk="ok")
    reply = await collect_reply(stream(content, terminal))
    events = [content.model_dump(mode="json"), terminal.model_dump(mode="json")]
    assert reply == {**outcome, "events": events}
    assert events[-1]["chunk"] == outcome
    assert await collect_reply(replay_reply(reply)) == reply
    with pytest.raises(ValueError, match="without a reply_end"):
        await collect_reply(stream(content))
    done = StreamChunk(chunk_type="done")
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
            display_chunk(chunk, {})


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
    from reme.components.agent.agent_wrapper import BaseAgentWrapper

    outcome = BaseAgentWrapper._reply_result(session_id="s", result="ok", raw={})
    chunk = BaseAgentWrapper._reply_end({**outcome, **fields}, "t")
    with pytest.raises(ValueError, match="reply_end"):
        display_chunk(chunk, {})


def test_done_is_a_marker_without_content():
    assert "done" not in StreamChunk().model_dump()
    with pytest.raises(ValueError):
        StreamChunk(chunk="tail", done=True)
    with pytest.raises(ValueError, match="content"):
        StreamChunk(chunk_type="done", chunk="tail")


@pytest.mark.asyncio
async def test_stream_tail_is_delivered_identically_over_http():
    class Producer(StreamJob):
        async def _run_steps(self, context):
            await context.add_stream_chunk(StreamChunk(chunk="tail"))

    job = Producer(name="tail")
    async with job.stream() as chunks:
        local = [chunk async for chunk in chunks]
    assert [chunk.chunk_type for chunk in local] == ["content", "done"]
    api = FastAPI()
    register_stream(api, job, {job.name}, {})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        response = await client.post("/tail", json={})
        data = [line[5:] async for line in response.aiter_lines() if line.startswith("data:")]
    assert data == [local[0].model_dump_json(), "[DONE]"]
