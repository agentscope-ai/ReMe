"""Foreground leases and urgent native delivery are independent."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio

import pytest

from reme.steps.proactive.agent_api import AskAgentStep
from reme.steps.proactive.chat import ProcessChatNotificationsStep
from reme.steps.proactive.tools import SubmitChatReplyStep, ManageProactiveRuntimeStep
from reme.core.context import RuntimeContext
from .proactive_helpers import running_system, emit_notification, queue_event


@pytest.mark.parametrize("priority", ["P0", "P1", "P2"])
@pytest.mark.asyncio
async def test_urgent_delivery_can_reach_an_active_foreground_turn(tmp_path, monkeypatch, priority):
    async with running_system(tmp_path) as (manager, context, wrapper):
        ref = await emit_notification(manager, context, priority=priority)
        chat = context.components["agent_runtime"]["Remy"]
        session = await chat.ensure_session({})
        wrapper.states[session] = "active"
        read = wrapper.read_session

        async def active(sid):
            value = await read(sid)
            return value.model_copy(update={"last_turn_id": "active-turn"})

        monkeypatch.setattr(wrapper, "read_session", active)
        entered, release = asyncio.Event(), asyncio.Event()

        async def foreground():
            async with chat.chat_turn():
                entered.set()
                await release.wait()

        task = asyncio.create_task(foreground())
        await entered.wait()

        async def reply(_query, **options):
            return await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                action="send",
                content="Urgent",
                **options["injected_job_kwargs"],
            )

        monkeypatch.setattr(wrapper, "reply", reply)
        try:
            response = await asyncio.wait_for(
                ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(
                    priority=priority,
                    msg_ids=[ref.id],
                ),
                1,
            )
            if priority == "P0":
                assert response.answer["sent"] and len(wrapper.messages[session]) == 1
            else:
                assert response.answer == {"skipped": "busy"} and ref.id in await chat.inbox.pending_ids()
            assert not task.done()
        finally:
            release.set()
            await task


@pytest.mark.parametrize("kind", ["service", "tool"])
@pytest.mark.asyncio
async def test_readonly_questions_wait_for_the_captured_run_and_share_its_session(tmp_path, kind):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (
        manager,
        context,
        wrapper,
    ):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)
        batch = await runtime.inbox.claim()
        runtime.last_started_at = runtime.now()
        runtime.begin_run(batch)
        step = (
            AskAgentStep(app_context=context, agent_runtime="Remy")
            if kind == "service"
            else ManageProactiveRuntimeStep(app_context=context, agent_runtime="Remy")
        )

        async def ask(question):
            values = {"query": question} if kind == "service" else {"action": "query", "question": question}
            return await step.copy()(RuntimeContext(stream_queue=asyncio.Queue()), agent_name="monitor", **values)

        questions = [asyncio.create_task(ask(q)) for q in ("First?", "Second?")]
        await asyncio.sleep(0)
        assert not wrapper.turns
        source = await runtime.ensure_session({}, new=True)
        runtime.active_run["session_id"] = source
        await runtime.commit_round(batch, None, source, None)
        runtime.finish_run("completed")
        assert all(result.success for result in await asyncio.gather(*questions))
        assert [text for text, _ in wrapper.turns] == ["First?", "Second?"]
        for _, options in wrapper.turns:
            assert options["resume"] == source
            assert options["sandbox"] == "read-only" and options["job_tools"] == options["skills"] == []
            assert options["effort"] == runtime.binding.effort == "low"
        assert len(wrapper.created) == len(await runtime.inbox.receipts()) == 1


@pytest.mark.asyncio
async def test_waiters_stay_on_their_run_across_failure_cancellation_and_rollover(tmp_path):
    async with running_system(tmp_path, runtimes=[{"agent_name": "monitor", "agent_type": "event"}]) as (
        manager,
        _,
        wrapper,
    ):
        runtime = await manager.resolve("monitor")
        await queue_event(manager)
        batch = await runtime.inbox.claim()
        runtime.last_started_at = runtime.now()
        runtime.begin_run(batch)

        async def select(run_id, timeout=None):
            async with runtime.query_session(run_id, wait_timeout=timeout) as session_id:
                return session_id

        with pytest.raises(TimeoutError, match=batch["token"]):
            await select(batch["token"], timeout=0.01)
        cancelled = asyncio.create_task(select(None))
        waiting = asyncio.create_task(select(None))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        runtime.finish_run("failed", "record validation failed")
        await runtime.inbox.nack(batch["token"])
        next_batch = await runtime.inbox.claim()
        runtime.begin_run(next_batch)
        with pytest.raises(ValueError, match="record validation failed"):
            await waiting
        source = await runtime.ensure_session({}, new=True)
        committed = asyncio.create_task(select(next_batch["token"]))
        await asyncio.sleep(0)
        await runtime.commit_round(next_batch, None, source, None)
        runtime.finish_run("completed")
        await queue_event(manager, identifier="another-input")
        newest = await runtime.inbox.claim()
        runtime.begin_run(newest)
        await runtime.ensure_session({}, new=True)
        assert await committed == await select(next_batch["token"]) == source
        with pytest.raises(ValueError, match="No completed"):
            await select("another-tasks-run")
        assert not wrapper.turns
        runtime.finish_run("interrupted")
        await runtime.inbox.nack(newest["token"])


@pytest.mark.parametrize("arrival", ["before_snapshot", "during_snapshot", "during_eligibility"])
@pytest.mark.asyncio
async def test_p0_does_not_overtake_a_queued_foreground_request(tmp_path, monkeypatch, arrival):
    async with running_system(tmp_path) as (manager, context, wrapper):
        ref = await emit_notification(manager, context, priority="P0")
        chat = context.components["agent_runtime"]["Remy"]
        session = await chat.ensure_session({})
        wrapper.states[session] = "active"
        entered, release = asyncio.Event(), asyncio.Event()

        async def foreground():
            async with chat.chat_turn():
                entered.set()
                await release.wait()

        active = asyncio.create_task(foreground())
        await entered.wait()
        queued = None

        async def queue_request():
            nonlocal queued
            queued = asyncio.create_task(foreground())
            await asyncio.sleep(0)

        read = wrapper.read_session

        async def snapshot(identifier):
            value = await read(identifier)
            if arrival == "during_snapshot" and queued is None:
                await queue_request()
            return value.model_copy(update={"last_turn_id": "active-turn"})

        async def eligible(_items):
            if arrival == "during_eligibility" and queued is None:
                await queue_request()
            return True

        monkeypatch.setattr(wrapper, "read_session", snapshot)
        if arrival == "before_snapshot":
            await queue_request()
        notifications = ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")
        try:
            with pytest.raises(RuntimeError, match="foreground|conversation changed"):
                async with chat.notification_turn(
                    session,
                    "P0",
                    [ref.id],
                    format_item=notifications.format_item,
                    eligible=eligible,
                ) as turn:
                    await chat.submit_reply(turn.id, "send", "Old reminder")
            assert ref.id in await chat.inbox.pending_ids()
            assert not wrapper.messages[session]
        finally:
            release.set()
            await active
            if queued is not None:
                await queued
