"""Native session history, activity and service contracts."""

# pylint: disable=protected-access,redefined-outer-name,missing-function-docstring,too-many-locals

import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from openai_codex.generated.v2_all import ThreadItem

from reme.components.agent.agent_wrapper import (
    AsAgentWrapper,
    BaseAgentWrapper,
    CodexAgentWrapper,
)
from reme.components.agent.agent_wrapper.agentscope.state_io import AsStateHandler
from reme.components.agent.agent_wrapper.codex import session_history
from reme.components.agent.codex_app_server import SdkCodexAppServer, rollout_records
from reme.components.agent.codex_app_server import _session_history as history
from reme.core.context import ApplicationContext
from reme.enumeration import ComponentEnum
from reme.schema import SessionMessage, SessionSnapshot, SessionStatus


@pytest.mark.asyncio
async def test_agentscope_empty_session_is_persisted_resumable_and_idle(tmp_path):
    wrapper = AsAgentWrapper(app_context=ApplicationContext(workspace_dir=str(tmp_path)), as_llm="")
    session_id = await wrapper.create_session()
    state = await AsStateHandler.for_session(wrapper.session_path, session_id).load()
    assert state.session_id == session_id and not state.context
    assert (await wrapper.get_session_status(session_id)).status == "idle"
    assert await wrapper.session_exists(session_id)
    snapshot = await wrapper.read_session(session_id)
    assert snapshot.session_id == session_id and not snapshot.messages


def test_read_native_usage_ignores_estimates_and_an_incomplete_tail_without_writing(tmp_path):
    path = tmp_path / "rollout.jsonl"
    records = [
        {"type": "session_meta", "payload": {}},
        {
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {"total_tokens": 900000},
                    "total_token_usage": {"input_tokens": 50, "output_tokens": 7, "total_tokens": 57},
                },
            },
        },
        {"type": "event_msg", "payload": {"type": "token_count", "info": None}},
    ]
    original = "\n".join(json.dumps(row) for row in records) + '\n{"type":'
    path.write_text(original)
    assert history.read_token_usage(SimpleNamespace(path=str(path)), tmp_path).model_dump() == {
        "input_tokens": 50,
        "output_tokens": 7,
        "total_tokens": 57,
    }
    assert path.read_text() == original
    assert history.read_token_usage(SimpleNamespace(path=None), tmp_path).total_tokens == 0


def test_read_native_usage_rejects_escaped_paths_and_complete_corruption(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        history.read_token_usage(SimpleNamespace(path=str(tmp_path.parent / "outside.jsonl")), tmp_path)
    path = tmp_path / "bad.jsonl"
    path.write_text("{broken}\n")
    with pytest.raises(rollout_records.RolloutRecordError, match="bad.jsonl line=1 offset=0"):
        history.read_token_usage(SimpleNamespace(path=str(path)), tmp_path)


def turn(identifier, query, answer):
    return SimpleNamespace(
        id=identifier,
        items=[
            ThreadItem.model_validate(
                {"type": "userMessage", "id": identifier + "-user", "content": [{"type": "text", "text": query}]},
            ),
            ThreadItem.model_validate({"type": "agentMessage", "id": identifier + "-answer", "text": answer}),
        ],
    )


class NativeSession:
    """Mock only the native SDK transport; retain real locking and workspace persistence."""

    def __init__(self, server):
        path = server.session_path / "sessions" / "test.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("")
        self.thread = SimpleNamespace(
            id="session-1",
            path=str(path),
            turns=[turn("turn-1", "A", "B")],
            status=SimpleNamespace(root=SimpleNamespace(type="idle", active_flags=[])),
        )
        self.threads = {self.thread.id: self.thread}
        self.handle = SimpleNamespace(id=self.thread.id, read=AsyncMock(side_effect=self.read))
        self.client = SimpleNamespace(
            _client=SimpleNamespace(
                thread_read=AsyncMock(side_effect=self.read),
                request=AsyncMock(side_effect=self.request),
            ),
            thread_resume=AsyncMock(return_value=self.handle),
        )
        self.handle._codex = self.client
        self.injections = []

    async def read(self, session_id=None, **_kwargs):
        return SimpleNamespace(thread=self.threads[session_id] if session_id else self.thread)

    async def request(self, method, _params, **_kwargs):
        if method == "thread/inject_items":
            self.injections.extend(_params["items"])
            with Path(self.thread.path).open("a", encoding="utf-8") as stream:
                for item in _params["items"]:
                    stream.write(json.dumps({"type": "response_item", "payload": item, "timestamp": "now"}) + "\n")
            return SimpleNamespace()
        if method == "thread/loaded/list":
            return SimpleNamespace(data=list(self.threads), next_cursor=None)
        if method == "thread/unsubscribe":
            return SimpleNamespace(status="unsubscribed")
        raise AssertionError(f"Unexpected native request: {method}")


@pytest.mark.asyncio
async def test_session_snapshot_exposes_the_validated_native_file_and_turn(runtime, tmp_path):
    server, native = runtime
    snapshot = await server.read_session("session-1")
    assert snapshot.path == native.thread.path
    assert snapshot.last_turn_id == "turn-1"
    native.thread.path = str(tmp_path.parent / "outside.jsonl")
    with pytest.raises(ValueError, match="outside its configured home"):
        await server.read_session("session-1")


@pytest.mark.asyncio
async def test_codex_message_times_use_native_item_start_and_turn_fallback(runtime):
    server, native = runtime
    first = native.thread.turns[0]
    first.started_at = 1796607660
    first.items[0].root.started_at_ms = 1796607660123
    first.items[1].root.started_at_ms = 1796607720456
    second = turn("turn-2", "C", "D")
    second.started_at = 1796607800
    native.thread.turns.append(second)
    snapshot = await server.read_session("session-1")
    assert [datetime.fromisoformat(message.created_at).timestamp() for message in snapshot.messages] == [
        1796607660.123,
        1796607720.456,
        1796607800,
        1796607800,
    ]
    assert (await server.read_session("session-1")).messages == snapshot.messages


@pytest.mark.parametrize("user_time", ["2026-12-07T01:41:00Z", "2026-12-07T09:41:00"])
def test_legacy_codex_times_and_reminder_provenance_recover_without_rewriting_sources(tmp_path, user_time):
    path = tmp_path / "rollout.jsonl"
    records = [
        {"type": "turn_context", "payload": {"turn_id": "old"}},
        {
            "type": "response_item",
            "timestamp": user_time,
            "payload": {"type": "message", "role": "user"},
        },
        {
            "type": "event_msg",
            "timestamp": "2026-12-07T01:42:00Z",
            "payload": {"type": "item_started", "item": {"type": "Reasoning"}},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-07T01:43:00Z",
            "payload": {"type": "message", "role": "assistant"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-07T02:06:00Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "id": session_history.item_id("session-1", "reminder", "old", "idle"),
                "content": [{"type": "output_text", "text": "reminder"}],
            },
        },
    ]
    original = "".join(json.dumps(record) + "\n" for record in records)
    path.write_text(original)
    snapshot = SessionSnapshot(
        session_id="session-1",
        state=SessionStatus(session_id="session-1", status="idle"),
        path=str(path),
        messages=[
            SessionMessage(id="user", turn_id="old", role="user", content="question"),
            SessionMessage(id="assistant", turn_id="old", role="assistant", content="answer"),
            SessionMessage(id="unknown", turn_id="missing", role="assistant", content="undated"),
            SessionMessage(
                id="known",
                turn_id="old",
                role="assistant",
                content="known",
                created_at="2026-12-07T01:42:01Z",
            ),
        ],
    )
    restored = session_history.restore_history(snapshot, tmp_path)
    by_id = {message.id: message.created_at for message in restored.messages}
    assert by_id == {
        "user": user_time if user_time.endswith("Z") else datetime.fromisoformat(user_time).astimezone().isoformat(),
        "assistant": "2026-12-07T01:42:00Z",
        "unknown": None,
        "known": "2026-12-07T01:42:01Z",
        "reme-proactive-reminder": "2026-12-07T02:06:00Z",
    }
    assert path.read_text() == original
    assert datetime.fromisoformat(by_id["user"]).tzinfo is not None


def test_legacy_provider_local_times_include_the_host_offset_before_transport():
    value = "2026-12-07T09:41:00"
    message = SessionMessage(id="local", role="user", content="question", created_at=value)
    assert datetime.fromisoformat(message.created_at) == datetime.fromisoformat(value).astimezone()
    aware = "2026-12-07T01:41:00Z"
    assert SessionMessage(id="utc", role="user", content="question", created_at=aware).created_at == aware


@pytest.mark.asyncio
async def test_session_path_lookup_returns_the_native_file_without_reading_history(runtime):
    server, native = runtime
    assert await server.get_session_path("session-1") == Path(native.thread.path).resolve()
    native.client._client.thread_read.assert_awaited_once_with("session-1", include_turns=False)
    native.client.thread_resume.assert_not_awaited()
    assert not (server.workspace_path / "session" / "proactive").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("native_path", [None, ""])
async def test_session_path_lookup_returns_none_when_native_storage_has_no_path(runtime, native_path):
    server, native = runtime
    native.thread.path = native_path
    assert await server.get_session_path("session-1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("symlink", [False, True])
async def test_session_path_lookup_rejects_paths_outside_the_configured_home(runtime, tmp_path, symlink):
    server, native = runtime
    outside = tmp_path / "outside.jsonl"
    if symlink:
        link = server.session_path / "sessions" / "link.jsonl"
        link.symlink_to(outside)
        native.thread.path = str(link)
    else:
        native.thread.path = str(outside)
    with pytest.raises(ValueError, match="outside its configured home"):
        await server.get_session_path("session-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", ["", "../outside", "nested/session"])
async def test_session_path_lookup_rejects_invalid_ids_before_calling_codex(runtime, session_id):
    server, native = runtime
    with pytest.raises(ValueError, match="Session/message IDs must contain"):
        await server.get_session_path(session_id)
    native.client._client.thread_read.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_path_lookup_propagates_native_lookup_errors(runtime):
    server, native = runtime
    native.client._client.thread_read.side_effect = RuntimeError("session not found")
    with pytest.raises(RuntimeError, match="session not found"):
        await server.get_session_path("missing-session")


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [False, True])
async def test_new_thread_observation_waits_for_native_metadata_without_losing_the_subscription(runtime, active):
    from openai_codex import InternalRpcError

    from reme.components.agent.codex_app_server.sdk import _ThreadState

    server, native = runtime
    state = _ThreadState()
    state.initializing = True
    if active:
        state.completion = asyncio.get_running_loop().create_future()
    server._threads["session-1"] = state
    native.client._client.thread_read.side_effect = InternalRpcError(-32603, "rollout at /native/new.jsonl is empty")
    assert await server.session_exists("session-1")
    assert await server.get_session_path("session-1") is None
    assert (await server.get_session_status("session-1")).status == ("active" if active else "idle")
    initial = await server.read_session("session-1")
    assert initial.session_id == "session-1" and not initial.messages
    native.client._client.thread_read.side_effect = native.read
    assert (await server.read_session("session-1")).messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initializing,message",
    [(False, "rollout at /native/old.jsonl is empty"), (True, "permission denied"), (True, "corrupt session metadata")],
)
async def test_other_native_metadata_errors_remain_visible(runtime, initializing, message):
    from openai_codex import InternalRpcError

    from reme.components.agent.codex_app_server.sdk import _ThreadState

    server, native = runtime
    server._threads["session-1"] = _ThreadState(
        initializing=initializing,
        completion=asyncio.get_running_loop().create_future(),
    )
    native.client._client.thread_read.side_effect = InternalRpcError(-32603, message)
    for read in [server.get_session_path, server.get_session_status, server.read_session]:
        with pytest.raises(InternalRpcError):
            await read("session-1")


@pytest_asyncio.fixture
async def runtime(tmp_path, monkeypatch):
    server = SdkCodexAppServer(
        name="default",
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        auth_mode="oauth",
    )
    native = NativeSession(server)
    monkeypatch.setattr(server, "_get_client", AsyncMock(return_value=native.client))
    await server.start()
    try:
        yield server, native
    finally:
        await server.close()


@pytest_asyncio.fixture
async def codex_wrapper(runtime):
    server, native = runtime
    server.app_context.components = {ComponentEnum.CODEX_APP_SERVER: {"default": server}}
    wrapper = CodexAgentWrapper(app_context=server.app_context)
    await wrapper.start()
    try:
        yield wrapper, native
    finally:
        await wrapper.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "assistant"])
async def test_codex_append_is_native_durable_and_idempotent(codex_wrapper, role):
    wrapper, native = codex_wrapper
    message = await wrapper.append_session("session-1", "injected", message_id="one", role=role, delivery="immediate")
    assert (message.role, message.content, message.source) == (role, "injected", "proactive")
    assert (message.turn_id, message.origin_session_id, message.delivery) == ("turn-1", "session-1", "immediate")
    assert native.injections[0]["content"] == [
        {"type": "output_text" if role == "assistant" else "input_text", "text": "injected"},
    ]
    restarted = CodexAgentWrapper(app_context=wrapper.app_context)
    try:
        snapshot = await restarted.read_session("session-1")
        assert [item.content for item in snapshot.messages] == ["A", "B", "injected"]
        assert (
            await restarted.append_session(
                "session-1",
                "injected",
                message_id="one",
                role=role,
                expected_turn_id="stale",
            )
            == message
        )
        assert len(native.injections) == 1
        with pytest.raises(ValueError, match="different content or role"):
            await restarted.append_session("session-1", "changed", message_id="one", role=role)
        with pytest.raises(ValueError, match="different content or role"):
            await restarted.append_session(
                "session-1",
                "injected",
                message_id="one",
                role="assistant" if role == "user" else "user",
            )
    finally:
        await restarted.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [{"role": "system"}, {"content": " "}, {"message_id": "../escape"}, {"timeout": 0}, {"delivery": "later"}],
)
async def test_codex_invalid_append_never_resumes_or_writes(codex_wrapper, kwargs):
    wrapper, native = codex_wrapper
    with pytest.raises(ValueError):
        await wrapper.append_session("session-1", **{"content": "text", "message_id": "one", **kwargs})
    native.client.thread_resume.assert_not_awaited()
    assert not native.injections


@pytest.mark.asyncio
async def test_codex_revision_rejects_stale_content_without_a_new_model_turn(codex_wrapper):
    wrapper, native = codex_wrapper
    before = await wrapper.read_session("session-1")
    await wrapper.append_session("session-1", "Stop reminders", message_id="stop", role="user")
    after = await wrapper.read_session("session-1")
    assert after.last_turn_id == before.last_turn_id and after.revision != before.revision
    with pytest.raises(RuntimeError, match="Session changed"):
        await wrapper.append_session("session-1", "Old reminder", message_id="old", expected_revision=before.revision)
    assert len(native.injections) == 1
    await wrapper.append_session(
        "session-1",
        "Current reminder",
        message_id="current",
        expected_revision=after.revision,
    )
    await wrapper.append_session("session-1", "Stop reminders", message_id="stop", role="user", expected_revision="old")
    assert len(native.injections) == 2


@pytest.mark.asyncio
async def test_codex_append_shares_generation_lease_and_checks_turn_guard(codex_wrapper):
    wrapper, native = codex_wrapper
    async with wrapper.app_server.thread("session-1"):
        with pytest.raises(TimeoutError):
            await wrapper.append_session("session-1", "queued", message_id="one", timeout=0.01)
    with pytest.raises(RuntimeError, match="Session changed"):
        await wrapper.append_session("session-1", "stale", message_id="one", expected_turn_id="old")
    assert not native.injections


@pytest.mark.asyncio
async def test_codex_cancelled_append_finishes_before_releasing_lease(codex_wrapper):
    wrapper, native = codex_wrapper
    entered, release = asyncio.Event(), asyncio.Event()
    request = native.client._client.request.side_effect

    async def blocked(method, params, **kwargs):
        if method == "thread/inject_items":
            entered.set()
            await release.wait()
        return await request(method, params, **kwargs)

    native.client._client.request.side_effect = blocked
    pending = asyncio.create_task(wrapper.append_session("session-1", "once", message_id="one"))
    await entered.wait()
    pending.cancel()
    pending.cancel()
    await asyncio.sleep(0)
    assert not pending.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await wrapper.append_session("session-1", "once", message_id="one")
    assert len(native.injections) == 1


@pytest.mark.asyncio
async def test_codex_append_recovers_a_lost_receipt_without_injecting_twice(codex_wrapper):
    wrapper, native = codex_wrapper
    request = native.client._client.request.side_effect

    async def lose_receipt(method, params, **kwargs):
        result = await request(method, params, **kwargs)
        if method == "thread/inject_items":
            raise RuntimeError("lost append receipt")
        return result

    native.client._client.request.side_effect = lose_receipt
    with pytest.raises(RuntimeError, match="lost append receipt"):
        await wrapper.append_session("session-1", "once", message_id="one")
    message = await wrapper.append_session("session-1", "once", message_id="one")
    assert message.content == "once" and len(native.injections) == 1


def test_codex_native_appends_tolerate_only_an_incomplete_tail(tmp_path):
    path = tmp_path / "rollout.jsonl"
    record = {
        "type": "response_item",
        "payload": {
            "type": "message",
            "id": session_history.item_id("session-1", "one", None, "idle"),
            "role": "assistant",
            "content": [{"type": "output_text", "text": "native text"}],
        },
    }
    path.write_text(json.dumps(record) + '\n{"type":')
    assert session_history.read_appends(str(path), tmp_path)[0].content == "native text"
    path.write_bytes((json.dumps(record) + "\n").encode() + b'{"type":"\xe4')
    assert session_history.read_appends(str(path), tmp_path)[0].content == "native text"
    path.write_text(json.dumps(record) + "\n{broken}\n")
    with pytest.raises(rollout_records.RolloutRecordError, match="rollout.jsonl line=2"):
        session_history.read_appends(str(path), tmp_path)
    with pytest.raises(ValueError, match="outside"):
        session_history.read_appends(str(tmp_path.parent / "outside.jsonl"), tmp_path)


def test_padded_rollout_recovers_provenance_and_usage_without_rewriting(tmp_path, monkeypatch):
    path = tmp_path / "rollout-test.jsonl"
    logger = Mock()
    monkeypatch.setattr(rollout_records, "get_logger", lambda: logger)
    now = 100.0
    monkeypatch.setattr(rollout_records, "monotonic", lambda: now)
    payload = {
        "type": "message",
        "id": session_history.item_id("s", "one", None, "idle"),
        "role": "assistant",
        "content": [{"type": "output_text", "text": "会话正文"}],
    }
    usage = {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 7}}}
    raw = (
        b'{"type":"session_meta"}\n'
        + b"\0" * 824
        + json.dumps({"type": "response_item", "payload": payload}, ensure_ascii=False).encode()
        + b"\n"
        + json.dumps({"type": "event_msg", "payload": usage}).encode()
        + b"\n"
    )
    path.write_bytes(raw)
    for _ in range(2):
        messages = session_history.read_appends(str(path), tmp_path, session_id="s")
        assert [(item.content, item.id) for item in messages] == [("会话正文", "reme-proactive-one")]
    assert logger.warning.call_count == 1
    now += 61
    assert history.read_token_usage(SimpleNamespace(path=path, id="s"), tmp_path).input_tokens == 7
    assert logger.warning.call_count == 2
    message = logger.warning.call_args.args[0]
    assert all(
        part in message
        for part in (
            "session=s",
            "line=2",
            "offset=24",
            "leading_nuls=824",
            "retry=recovered",
            "occurrences=2",
        )
    )
    assert "会话正文" not in message and path.read_bytes() == raw


def test_codex_append_projection_keeps_initial_and_missing_anchors():
    snapshot = SessionSnapshot(
        session_id="session-1",
        state=SessionStatus(session_id="session-1", status="idle"),
        messages=[SessionMessage(id="answer", role="assistant", content="answer", turn_id="turn-1")],
    )
    appends = [
        SessionMessage(id="initial", role="assistant", content="initial"),
        SessionMessage(id="after", role="assistant", content="after", turn_id="turn-1"),
        SessionMessage(id="old", role="assistant", content="old", turn_id="missing"),
    ]
    result = session_history.merge_appends(snapshot, appends)
    assert [message.content for message in result.messages] == ["initial", "answer", "after", "old"]


@pytest.mark.parametrize("archived", [False, True])
def test_codex_native_fork_inherits_only_its_immutable_prefix(tmp_path, archived):
    directory = tmp_path / ("archived_sessions" if archived else "sessions")
    directory.mkdir()
    source = directory / "rollout-time-parent.jsonl"
    child = tmp_path / "sessions" / "rollout-time-child.jsonl"
    child.parent.mkdir(exist_ok=True)
    payload = {
        "type": "message",
        "id": session_history.item_id("parent", "one", None, "immediate"),
        "role": "assistant",
        "content": [{"type": "output_text", "text": "已继承的消息"}],
    }
    prefix = b"\0" * 8 + (json.dumps({"type": "response_item", "payload": payload}, ensure_ascii=False) + "\n").encode()
    source.write_bytes(prefix + b"{later malformed parent content}\n")
    child.write_text(
        json.dumps(
            {
                "type": "session_meta",
                "payload": {"history_base": {"thread_id": "parent", "end_byte_offset": len(prefix)}},
            },
        )
        + "\n",
    )
    messages = session_history.read_appends(str(child), tmp_path)
    assert len(messages) == 1 and messages[0].content == "已继承的消息"
    assert messages[0].origin_session_id == "parent" and messages[0].delivery == "immediate"


@pytest.mark.parametrize("invalid_base", ["../parent", "missing", "child"])
def test_codex_native_fork_rejects_invalid_missing_or_cyclic_bases(tmp_path, invalid_base):
    directory = tmp_path / "sessions"
    directory.mkdir()
    path = directory / "rollout-time-child.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "session_meta",
                "payload": {"history_base": {"thread_id": invalid_base, "end_byte_offset": 1000}},
            },
        )
        + "\n",
    )
    with pytest.raises((ValueError, FileNotFoundError)):
        session_history.read_appends(str(path), tmp_path)


@pytest.mark.asyncio
async def test_read_and_status_do_not_wait_behind_generation(runtime):
    server, native = runtime
    async with server.thread("session-1"):
        native.thread.status.root.type = "active"
        native.thread.status.root.active_flags = ["waitingOnUserInput"]
        try:
            async with asyncio.timeout(0.5):
                status = await server.get_session_status("session-1")
                snapshot = await server.read_session("session-1")
                path = await server.get_session_path("session-1")
            assert status.status == snapshot.state.status == "active"
            assert path == Path(native.thread.path).resolve()
            assert status.active_flags == ["waitingOnUserInput"]
        finally:
            native.thread.status.root.type = "idle"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_turn_history_remains_readable_when_the_lease_finishes(runtime, cancelled):
    server, native = runtime
    native.handle.turn = AsyncMock(return_value=SimpleNamespace())
    entered = asyncio.Event()

    async def run():
        async with server.thread("session-1") as loaded:
            await server.turn(loaded, "next")
            native.thread.turns.append(turn("turn-2", "next", "answer"))
            server._threads["session-1"].completion.set_result(None)
            entered.set()
            if cancelled:
                await asyncio.Event().wait()

    task = asyncio.create_task(run())
    await asyncio.wait_for(entered.wait(), timeout=1)
    if cancelled:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task
    snapshot = await server.read_session("session-1")
    assert [item.content for item in snapshot.messages] == ["A", "B", "next", "answer"]


@pytest.mark.asyncio
async def test_failed_final_idle_check_preserves_committed_history(
    runtime,
    monkeypatch,
):
    server, native = runtime
    native.handle.turn = AsyncMock(return_value=SimpleNamespace())
    wait_idle = server.wait_idle

    async def fail_final_check(thread):
        if native.handle.turn.await_count:
            raise RuntimeError("status temporarily unavailable")
        await wait_idle(thread)

    monkeypatch.setattr(server, "wait_idle", fail_final_check)
    with pytest.raises(RuntimeError, match="status temporarily unavailable"):
        async with server.thread("session-1") as loaded:
            await server.turn(loaded, "committed")
            native.thread.turns.append(turn("turn-2", "committed", "answer"))
            server._threads["session-1"].completion.set_result(None)
    assert (await server.read_session("session-1")).messages[-1].content == "answer"


class UnsupportedAgent(BaseAgentWrapper):
    """Existing wrappers need not implement optional session capabilities."""

    async def reply(self, inputs, **kwargs):
        return {}


@pytest.mark.asyncio
async def test_optional_base_capabilities_fail_explicitly():
    agent = UnsupportedAgent()
    for operation, kwargs in (
        (agent.session_exists, {}),
        (agent.read_session, {}),
        (agent.get_session_status, {}),
        (agent.append_session, {"content": "text", "message_id": "one", "role": "user"}),
    ):
        with pytest.raises(NotImplementedError, match="UnsupportedAgent"):
            await operation("session-1", **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_metadata", [False, True])
async def test_missing_source_rollout_only_tolerated_before_first_history(runtime, missing_metadata):
    from openai_codex import InternalRpcError, InvalidRequestError

    from reme.components.agent.codex_app_server.sdk import _ThreadState
    from reme.schema.agent_session import SessionHistoryUnavailable

    server, native = runtime
    server._threads["session-1"] = _ThreadState(initializing=True)
    read = native.client._client.thread_read
    missing = InvalidRequestError(-32600, "invalid paginated history lineage for session-1: missing source rollout")
    if missing_metadata:
        missing = InternalRpcError(
            -32603,
            "failed to read thread: thread-store internal error: failed to read session metadata "
            "/native/rollout-date-session-1.jsonl: No such file or directory (os error 2)",
        )
    read.side_effect = missing
    assert not (await server.read_session("session-1")).messages
    read.side_effect = native.read
    assert (await server.read_session("session-1")).messages
    read.side_effect = missing
    with pytest.raises(SessionHistoryUnavailable):
        await server.read_session("session-1")
    read.side_effect = InvalidRequestError(
        -32600,
        "invalid paginated history lineage for another: missing source rollout",
    )
    with pytest.raises(InvalidRequestError):
        await server.read_session("session-1")


@pytest.mark.asyncio
async def test_cold_session_pins_the_job_schema_and_file_grant(tmp_path, monkeypatch):
    from reme import Application
    from reme.config import resolve_app_config

    def application(*, enable_read=True):
        cfg = resolve_app_config(config="studio", log_config=False, workspace_dir=str(tmp_path))
        cfg["jobs"]["read"]["enable_tool"] = enable_read
        return Application(**cfg)

    async with application() as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        session_id = await wrapper.create_session(job_tools=["read"])
    async with application(enable_read=False) as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        with pytest.raises(ValueError, match="unavailable as an Agent tool: read"):
            await wrapper._session_options({"resume": session_id})
    async with application() as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        options, original = await wrapper._session_options({"resume": session_id})
        assert options["job_tools"] == ["read"]

        async def offline_reply(query, **kwargs):
            from reme.enumeration import ChunkEnum
            from reme.schema import StreamChunk

            assert kwargs["job_tools"] == ["read"]
            outcome = wrapper._reply_result(session_id=session_id, result=query, raw={})
            yield StreamChunk(chunk_type=ChunkEnum.REPLY_END, session_id=session_id, chunk=outcome)

        monkeypatch.setattr(wrapper, "_reply_stream", offline_reply)
        events = [c async for c in app.run_stream_job("chat", session_id=session_id, query="continue")]
        assert events[-1].done and events[-2].chunk["result"] == "continue"
        with pytest.raises(ValueError, match="Cannot change job_tools"):
            await wrapper._session_options({"resume": session_id, "job_tools": ["read", "search"]})
        (grant,) = original["jobs"]["read"]["scopes"][0].values()
        assert grant["read_paths"]
        app.context.jobs["read"].step_specs[0][1]["read_paths"] = ["remefs://"]
        resumed, restored = await wrapper._session_options({"resume": session_id})
        assert restored == original
        (tmp_path / "outside.txt").write_text("outside first grant", encoding="utf-8")
        (reader,) = wrapper._job_tools(resumed)
        with pytest.raises(ValueError, match="not authorized"):
            await reader(path="remefs://outside.txt")
        app.context.jobs["read"].step_specs[0][1]["read_paths"] = ["remefs://daily"]
        with pytest.raises(ValueError, match="lost read_paths"):
            await wrapper._session_options({"resume": session_id})
        path = wrapper._binding_path(session_id)
        path.write_text(json.dumps({"options": original["options"]}), encoding="utf-8")
        with pytest.raises(ValueError, match="no effective tool binding"):
            await wrapper._session_options({"resume": session_id})
        assert (await wrapper.read_session(session_id)).session_id == session_id


@pytest.mark.asyncio
async def test_cold_resume_and_fork_enforce_original_python_and_shell_grants(tmp_path):
    from reme import Application
    from reme.config import resolve_app_config

    def app(ops, commands):
        config = resolve_app_config(config="studio", workspace_dir=str(tmp_path), log_to_file=False, log_config=False)
        config["components"]["file_system"]["default"]["python"] = {"exposed_ops": ops}
        config["components"]["file_system"]["default"]["commands"] = commands
        return Application(**config)

    jobs = ["shell", "python"]
    async with app(["ls"], ["ls", "python"]) as original:
        wrapper = original.context.components["agent_wrapper"]["default"]
        parent = await wrapper.create_session(job_tools=jobs)

    async with app(["ls", "stat"], ["ls", "stat", "python"]) as expanded:
        wrapper = expanded.context.components["agent_wrapper"]["default"]
        child = await wrapper.create_session(resume=parent, fork_session=True)
        fresh = await wrapper.create_session(job_tools=jobs)
        assert len({child, fresh, parent}) == 3
        for session in (parent, child, fresh):
            options, _ = await wrapper._session_options({"resume": session})
            shell, python = wrapper._job_tools(options)
            assert (await python(code="print(len(reme.ls()))")).content
            stat = "print(reme.stat('remefs://daily'))"
            for tool, args in (
                (python, {"code": stat}),
                (shell, {"cmd": f'python -c "{stat}"'}),
                (shell, {"cmd": "stat remefs://daily"}),
            ):
                if session == fresh:
                    assert (await tool(**args)).content
                else:
                    with pytest.raises(ValueError):
                        await tool(**args)

    async with app(["stat"], ["stat", "python"]) as reduced:
        wrapper = reduced.context.components["agent_wrapper"]["default"]
        for fork in (False, True):
            with pytest.raises(ValueError, match="lost (commands|ops).*ls"):
                await wrapper.create_session(resume=parent, fork_session=fork)
        assert (await wrapper.read_session(parent)).session_id == parent
