"""Service streams and request-owned subscriptions compose Runtime state."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from contextlib import aclosing
import json
from unittest.mock import AsyncMock, Mock

import pytest

from reme.components.agent_wrapper.codex.session_history import read_appends
from reme.components.codex_app_server import rollout_records
from reme.core.context import RuntimeContext
from reme.schema import SessionMessage, SessionSnapshot, SessionStatus, StreamChunk
from reme.steps.proactive.agent_api import (
    AskAgentStep,
    CancelAgentTurnStep,
    AgentNewSessionStep,
    AgentSessionStep,
    AgentViews,
)
from reme.steps.proactive.chat import ChatAgentStep
from reme.steps.proactive.tools.manage_proactive_runtime import ManageProactiveRuntimeStep
from .proactive_helpers import completed_task_session, running_system, queue_event


@pytest.mark.parametrize("entrypoint", ["chat", "query"])
@pytest.mark.parametrize("will_retry", [False, True])
@pytest.mark.asyncio
async def test_nonstream_execution_retains_provider_error_outcomes(tmp_path, monkeypatch, entrypoint, will_retry):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (
        manager,
        context,
        wrapper,
    ):
        runtime = await manager.resolve("monitor")
        await completed_task_session(manager, runtime)
        original = wrapper.reply_stream

        async def reply(*args, **kwargs):
            yield StreamChunk(chunk_type="error", chunk="Provider error", metadata={"will_retry": will_retry})
            async for chunk in original(*args, **kwargs):
                yield chunk

        monkeypatch.setattr(wrapper, "reply_stream", reply)
        if entrypoint == "chat":
            response = await ChatAgentStep(app_context=context, agent_runtime="Remy")(query="Hello")
        else:
            response = await ManageProactiveRuntimeStep(app_context=context, agent_runtime="Remy")(
                action="query",
                agent_name="monitor",
                question="Progress?",
            )
        assert response.success is will_retry


@pytest.mark.parametrize("agent_name", ["Remy", "monitor"])
@pytest.mark.parametrize(
    "status,stream_error",
    [("completed", False), ("failed", False), ("interrupted", False), ("waiting", False), ("completed", True)],
)
@pytest.mark.asyncio
async def test_conversation_preserves_outcome_metadata_inputs_and_one_transport(
    tmp_path,
    monkeypatch,
    agent_name,
    status,
    stream_error,
):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (
        manager,
        context,
        wrapper,
    ):
        task = await manager.resolve("monitor")
        await queue_event(manager)
        if agent_name != "Remy":
            await completed_task_session(manager, task)
        chunks = []

        async def reply(_query, **options):
            if stream_error:
                chunks.append(StreamChunk(chunk_type="error", chunk="Transport error"))
            chunks.extend(
                [
                    StreamChunk(chunk_type="content", chunk="Partial", turn_id="turn"),
                    StreamChunk(
                        chunk_type="reply_end",
                        status=status,
                        chunk={
                            "session_id": options["resume"],
                            "result": "Final",
                            "status": status,
                            "error": "Provider failed" if status == "failed" else None,
                            "raw": {"native": "retained"},
                            "usage": {"input_tokens": 3, "output_tokens": 2},
                            "structured_output": None,
                        },
                    ),
                ],
            )
            for chunk in chunks:
                yield chunk

        monkeypatch.setattr(wrapper, "reply_stream", reply)
        request = RuntimeContext(stream_queue=asyncio.Queue())
        request.response.metadata["earlier"] = "retained"
        response = await AskAgentStep(app_context=context, agent_runtime="Remy")(
            request,
            agent_name=agent_name,
            query="Hello",
        )
        assert response is request.response and response.success == (status == "completed" and not stream_error)
        assert (
            response.answer == "Final"
            and response.metadata["earlier"] == "retained"
            and response.metadata["raw"] == {"native": "retained"}
        )
        assert response.metadata["events"] == [chunk.model_dump(mode="json") for chunk in chunks]
        emitted = list(request.stream_queue._queue)
        assert all(chunk.chunk_type == "data" for chunk in emitted) and emitted[-1].chunk["outcome"] == status
        assert "native" not in str(emitted[-1].chunk) and request.get("agent_name") == agent_name
        assert await task.inbox.pending_ids() == {"event-1"} and not task.tasks
        if agent_name == "Remy":
            assert context.components["agent_runtime"]["Remy"].activity.phase == status
        else:
            assert len(wrapper.created) == 1 and response.metadata["session_id"] == "session-1"


@pytest.mark.parametrize("agent_name", ["Remy", "monitor", "timer"])
@pytest.mark.parametrize("completed", [True, False])
@pytest.mark.asyncio
async def test_all_round_turns_are_projected_without_mutating_native_history(tmp_path, agent_name, completed):
    async with running_system(
        tmp_path,
        runtimes=[
            {"agent_type": "event", "agent_name": "monitor"},
            {"agent_type": "time", "agent_name": "timer", "schedule": "0 8 * * *"},
        ],
    ) as (manager, context, wrapper):
        runtime = (
            context.components["agent_runtime"]["Remy"] if agent_name == "Remy" else await manager.resolve(agent_name)
        )
        sid = (
            await runtime.ensure_session({}) if agent_name == "Remy" else await completed_task_session(manager, runtime)
        )
        snapshot = SessionSnapshot(
            session_id=sid,
            last_turn_id="latest",
            state=SessionStatus(session_id=sid, status="idle" if completed else "active"),
            messages=[
                SessionMessage(id="old-user", role="user", content="Old", turn_id="old"),
                SessionMessage(id="old-answer", role="assistant", content="Old answer", turn_id="old"),
                SessionMessage(id="latest-user", role="user", content="Latest", turn_id="latest"),
                SessionMessage(
                    id="latest-answer",
                    role="assistant",
                    content="Result",
                    turn_id="latest",
                    completed=completed,
                    chunks=[StreamChunk(chunk_type="content", block_id="answer", chunk="Result")],
                ),
            ],
        )
        original = snapshot.model_dump()
        wrapper.read_session = AsyncMock(return_value=snapshot)
        value = (await AgentSessionStep(app_context=context, agent_runtime="Remy")(agent_name=agent_name)).answer
        assert [row["id"] for row in value["messages"]] == [
            "old-user",
            "old:assistant",
            "latest-user",
            "latest:assistant",
        ]
        assert value["messages"][-1]["completed"] is completed and snapshot.model_dump() == original
        assert (await runtime.current_session()).session_id == sid


@pytest.mark.asyncio
async def test_task_conversation_pins_a_committed_run_and_advertises_new_results(tmp_path):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (
        manager,
        context,
        wrapper,
    ):
        runtime = await manager.resolve("monitor")
        views = AgentViews(AgentSessionStep(app_context=context, agent_runtime="Remy"))
        async with aclosing(views.events("monitor", interval=0.01)) as events:
            initial = await anext(events)
            assert initial["type"] == "snapshot" and initial["agent"]["run_id"] is None
            assert initial["messages"] == []
            sid = await completed_task_session(manager, runtime)
            first_run, _ = await runtime.inbox.session_for_run()
            snapshot = SessionSnapshot(
                session_id=sid,
                last_turn_id="one",
                state=SessionStatus(session_id=sid, status="idle"),
                messages=[SessionMessage(id="input-1", role="user", content="First", turn_id="one")],
            )
            wrapper.read_session = AsyncMock(side_effect=lambda _: snapshot)
            first = await asyncio.wait_for(anext(events), 1)
            assert first["type"] == "snapshot" and first["agent"]["run_id"] == first_run
            snapshot.last_turn_id = "two"
            snapshot.messages.append(SessionMessage(id="input-2", role="user", content="Second", turn_id="two"))
            changed = await asyncio.wait_for(anext(events), 1)
            assert changed["type"] == "update" and [row["id"] for row in changed["messages"]] == ["input-2"]

            await queue_event(manager, runtime.name, "failed-input")
            batch = await runtime.inbox.claim(item_ids=["failed-input"])
            runtime.last_started_at = runtime.now()
            runtime.begin_run(batch)
            await runtime.ensure_session({}, new=True)
            runtime.finish_run("failed", "Test failure")
            await runtime.inbox.nack(batch["token"])
            assert (await views.read("monitor"))["agent"]["session_id"] == sid

            next_sid = await completed_task_session(manager, runtime, "next-input")
            next_run, _ = await runtime.inbox.session_for_run()
            next_snapshot = SessionSnapshot(
                session_id=next_sid,
                state=SessionStatus(session_id=next_sid, status="idle"),
            )
            wrapper.read_session.side_effect = {sid: snapshot, next_sid: next_snapshot}.__getitem__
            async with asyncio.timeout(1):
                while (changed := await anext(events))["latest_task_run_id"] != next_run:
                    assert changed["agent"]["run_id"] == first_run
            assert changed["agent"]["session_id"] == sid and changed["messages"] == []

            async with aclosing(views.events("monitor", run_id=first_run)) as resumed:
                assert (await anext(resumed))["agent"]["session_id"] == sid
            async with aclosing(views.events("monitor")) as latest:
                assert (await anext(latest))["agent"]["session_id"] == next_sid
        assert not runtime.live_turns.listeners


@pytest.mark.asyncio
async def test_remy_subscription_survives_damaged_task_history_and_definition(tmp_path):
    async with running_system(
        tmp_path,
        runtimes=[{"agent_type": "event", "agent_name": "monitor"}, {"agent_type": "event", "agent_name": "broken"}],
    ) as (
        manager,
        context,
        _,
    ):
        (manager.registry.path("monitor") / "sessions.jsonl").write_text("invalid record\n")
        broken = (await manager.resolve("broken")).config_path
        broken.write_text("invalid definition\n")
        views = AgentViews(AgentSessionStep(app_context=context, agent_runtime="Remy"))
        events = views.events("Remy")
        try:
            snapshot = await asyncio.wait_for(anext(events), 1)
            assert snapshot["type"] == "snapshot" and "agents" not in snapshot
            values = {item["agent_name"]: item for item in (await views.list())["items"]}
            assert (
                values["Remy"]["status"] == "idle"
                and values["monitor"]["status"] == values["broken"]["status"] == "error"
            )
            assert broken.read_text() == "invalid definition\n"
        finally:
            await events.aclose()


@pytest.mark.asyncio
async def test_chat_uses_its_recorded_id_when_the_native_path_is_temporarily_invisible(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (_, context, wrapper):
        chat = context.components["agent_runtime"]["Remy"]
        first = await ChatAgentStep(app_context=context, agent_runtime="Remy")(query="first")
        assert first.success
        session_id = (await chat.current_session()).session_id
        monkeypatch.setattr(wrapper, "session_exists", AsyncMock(return_value=False))
        second = await ChatAgentStep(app_context=context, agent_runtime="Remy")(query="second")
        assert second.success
        assert [options["resume"] for _, options in wrapper.turns] == [session_id, session_id]
        assert (await chat.sessions.list())["total"] == 1


@pytest.mark.asyncio
async def test_chat_watch_offers_new_session_when_current_backend_cannot_find_native_history(tmp_path):
    async with running_system(tmp_path) as (_, context, wrapper):
        rotate = AgentNewSessionStep(app_context=context, agent_runtime="Remy")
        first = (await rotate()).answer["agent"]["session_id"]
        del wrapper.messages[first]
        views = AgentViews(AgentSessionStep(app_context=context, agent_runtime="Remy"))
        events = views.events("Remy")
        try:
            async with asyncio.timeout(1):
                assert await anext(events) == {"type": "history_unavailable", "session_id": first}
        finally:
            await events.aclose()
        assert len(wrapper.created) == 1
        second = (await rotate(expected_session_id=first)).answer["agent"]["session_id"]
        assert second != first
        chat = context.components["agent_runtime"]["Remy"]
        assert (await chat.sessions.list())["total"] == 2


@pytest.mark.asyncio
async def test_unreadable_history_recovers_only_on_user_rotation_and_keeps_old_rollout(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (_, context, wrapper):

        audit = Mock()
        monkeypatch.setattr(rollout_records, "get_logger", lambda: audit)

        async def rotate(**kwargs):
            step = AgentNewSessionStep(app_context=context, agent_runtime="Remy")
            step.logger = audit
            return (await step(**kwargs)).answer["agent"]["session_id"]

        first = await rotate()
        path = tmp_path / "broken.jsonl"
        raw = b'\0\0{"type":"broken\x00value"}\n'
        path.write_bytes(raw)
        read_session = wrapper.read_session

        async def read_with_rollout(session_id):
            if session_id == first:
                read_appends(str(path), tmp_path, session_id=first)
            return await read_session(session_id)

        wrapper.read_session = read_with_rollout
        views = AgentViews(AgentSessionStep(app_context=context, agent_runtime="Remy"))
        events = views.events("Remy", interval=0.01, heartbeat=0.02)

        async def next_history_event():
            # A slow native read may emit keepalives before either the damage report or the replacement snapshot.
            async with asyncio.timeout(1):
                async for event in events:
                    if event["type"] != "heartbeat":
                        return event
            raise AssertionError("subscription ended before the next history event")

        try:
            unavailable = {"type": "history_unavailable", "session_id": first}
            assert await next_history_event() == unavailable
            assert await next_history_event() == unavailable
            assert len(wrapper.created) == 1
            second, retry = await asyncio.gather(rotate(expected_session_id=first), rotate(expected_session_id=first))
            assert second != first and retry == second
            runtime = context.components["agent_runtime"]["Remy"]
            async with runtime.chat_turn():
                assert (await rotate(expected_session_id=first)) == second
                with pytest.raises(RuntimeError, match="Chat Agent is busy"):
                    await rotate(expected_session_id=second)
            assert len(wrapper.created) == 2 and path.read_bytes() == raw
            audit.info.assert_any_call(f"Chat session rotated previous={first} new={second} reason=history_unavailable")
            audit.warning.assert_called_once()
            diagnostic = audit.warning.call_args.args[0]
            assert f"session={first} file=broken.jsonl line=1 offset=0" in diagnostic
            assert "retry=failed retry_error=JSONDecodeError" in diagnostic
            assert "value" not in diagnostic
            restored = await next_history_event()
            assert restored["type"] == "snapshot" and restored["agent"]["session_id"] == second
        finally:
            await events.aclose()


@pytest.mark.asyncio
async def test_listing_scans_once_and_observes_workspace_edits(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[{"agent_name": "monitor", "agent_type": "event"}]) as (
        manager,
        ctx,
        _,
    ):
        views = AgentViews(AgentSessionStep(app_context=ctx, agent_runtime="Remy"))
        path = manager.runtimes["monitor"].config_path
        load = Mock(wraps=manager.registry.load)
        monkeypatch.setattr(manager.registry, "load", load)
        assert (await views.list())["items"][-1]["enabled"]
        definition = json.loads(path.read_text())
        path.write_text(json.dumps({**definition, "enabled": False}))
        assert not (await views.list())["items"][-1]["enabled"]
        assert load.call_count == 2


@pytest.mark.asyncio
async def test_slow_history_allows_heartbeats_and_live_output(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (_, ctx, _wrapper):
        views = AgentViews(AgentSessionStep(app_context=ctx, agent_runtime="Remy"))
        sid = await views.chat.ensure_session({})
        events = views.events("Remy", interval=0.01, heartbeat=0.05)
        async with aclosing(events):
            assert (await anext(events))["type"] == "snapshot"
            started = asyncio.Event()

            async def stall(_name, _run_id):
                started.set()
                await asyncio.Future()

            monkeypatch.setattr(views, "native", stall)
            assert (await asyncio.wait_for(anext(events), 1))["type"] == "heartbeat"
            assert started.is_set()
            with views.chat.live_turns.observe("Remy", sid, "Hello") as publish:
                publish(StreamChunk(chunk_type="content", chunk="Live", turn_id="turn"))
                update = await asyncio.wait_for(anext(events), 1)
                assert update["messages"][-1]["content"] == "Live"
        assert not views.chat.live_turns.listeners


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["Remy", "monitor"])
async def test_foreground_reconnect_and_cancel_use_one_execution(tmp_path, monkeypatch, agent_name):
    async with running_system(tmp_path, runtimes=[{"agent_name": "monitor", "agent_type": "event"}]) as (
        manager,
        ctx,
        wrapper,
    ):
        if agent_name == "Remy":
            await ctx.components["agent_runtime"]["Remy"].ensure_session()
        else:
            await completed_task_session(manager, manager.runtimes[agent_name])
        started, release = asyncio.Event(), asyncio.Event()
        calls = []
        original = wrapper.reply_stream

        async def reply(query, **kwargs):
            calls.append(query)
            started.set()
            await release.wait()
            async for chunk in original(query, **kwargs):
                yield chunk

        monkeypatch.setattr(wrapper, "reply_stream", reply)
        args = {"agent_name": agent_name, "request_id": "r1", "query": "Hello"}

        def subscribe(**overrides):
            context = RuntimeContext(stream_queue=asyncio.Queue())
            step = AskAgentStep(app_context=ctx, agent_runtime="Remy")
            return context.stream_queue, asyncio.create_task(step(context, **{**args, **overrides}))

        queue, first = subscribe()
        assert (await queue.get()).chunk == {"request_id": "r1"}
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(started.wait(), 1)
        _, duplicate = subscribe()
        queue, attached = subscribe(resume=True)
        release.set()
        await asyncio.gather(attached, duplicate)
        assert calls == ["Hello"]
        assert list(queue._queue)[-1].chunk["outcome"] == "completed"
        created_at = list(queue._queue)[-1].chunk["created_at"]
        assert created_at is not None
        replay_queue, replay = subscribe(resume=True)
        await replay
        assert list(replay_queue._queue)[-1].chunk["created_at"] == created_at
        for overrides, error in [
            ({"query": "Other"}, "different query"),
            ({"request_id": "lost", "resume": True}, "unavailable"),
        ]:
            _, request = subscribe(**overrides)
            with pytest.raises(ValueError, match=error):
                await request
        started.clear()
        release.clear()
        queue, active = subscribe(request_id="r2")
        await asyncio.wait_for(started.wait(), 1)
        cancel = CancelAgentTurnStep(app_context=ctx, agent_runtime="Remy")
        await cancel(agent_name=agent_name, request_id="r2")
        await active
        assert list(queue._queue)[-1].chunk["outcome"] == "interrupted"
        await cancel(agent_name=agent_name, request_id="early")
        queue, early = subscribe(request_id="early")
        await early
        assert list(queue._queue)[-1].chunk["outcome"] == "interrupted"
        assert calls == ["Hello", "Hello"]


@pytest.mark.asyncio
async def test_missing_request_receipt_recovers_only_its_committed_native_turn(tmp_path):
    async with running_system(tmp_path, runtimes=[{"agent_name": "task", "agent_type": "event"}]) as (
        manager,
        context,
        wrapper,
    ):
        runtime = await manager.resolve("task")
        sid = await completed_task_session(manager, runtime)
        receipt = (await runtime.inbox.snapshot())["receipt"]
        wrapper.messages[sid] = [
            SessionMessage(id="u", role="user", content="Question", turn_id="t"),
            SessionMessage(id="a", role="assistant", content="Original answer", turn_id="t"),
        ]
        step = AskAgentStep(app_context=context, agent_runtime="Remy")
        args = {
            "request_id": "expired",
            "resume": True,
            "agent_name": "task",
            "run_id": receipt.metadata["run_id"],
            "resume_turn_id": "t",
            "query": "Question",
        }
        queue = asyncio.Queue()
        await step(RuntimeContext(stream_queue=queue), **args)
        assert queue.get_nowait().chunk["content"] == "Original answer"
        with pytest.raises(ValueError, match="matching"):
            await step(RuntimeContext(), **{**args, "query": "Different"})
        assert not wrapper.turns


@pytest.mark.asyncio
async def test_rotating_session_cancels_a_stalled_history_read(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (_, ctx, wrapper):
        views = AgentViews(AgentSessionStep(app_context=ctx, agent_runtime="Remy"))
        old = await views.chat.ensure_session({})
        started, cancelled = asyncio.Event(), asyncio.Event()
        original = wrapper.read_session

        async def read(session_id):
            if session_id == old:
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            return await original(session_id)

        monkeypatch.setattr(wrapper, "read_session", read)
        async with aclosing(views.events("Remy", interval=60)) as events:
            update = asyncio.create_task(anext(events))
            try:
                await asyncio.wait_for(started.wait(), 2)
                new = await views.chat.ensure_session({}, new=True)
                event = await asyncio.wait_for(update, 2)
                assert event["type"] == "snapshot" and event["agent"]["session_id"] == new
                assert cancelled.is_set()
            finally:
                update.cancel()
                await asyncio.gather(update, return_exceptions=True)
