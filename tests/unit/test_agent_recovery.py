"""Durable handoffs recover local and native side effects without rerunning models."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from unittest.mock import AsyncMock

import pytest

from reme.steps.proactive.chat import ProcessChatNotificationsStep
from reme.steps.proactive.agent_api import AgentSessionStep, AgentViews
from reme.steps.proactive.tools import SubmitChatReplyStep
from reme.schema import SessionMessage
from reme.schema.agent_inbox import NotificationRef
from reme.constants import PROACTIVE_MESSAGE_ID_PREFIX
from reme.components.agent_wrapper.session_append import SessionAppendRejected
from .proactive_helpers import running_system, emit_notification


@pytest.mark.asyncio
async def test_pending_outbox_reads_only_unfinished_deliveries(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (manager, context, _):
        await emit_notification(manager, context)
        runtime = await manager.resolve("monitor")
        reference = NotificationRef.from_record("monitor", "daily/2026-12-01/monitor_120000.md", manager.now())
        pending = await runtime.outbox.prepare_reference(reference)
        read = AsyncMock(wraps=runtime.outbox.read)
        monkeypatch.setattr(runtime.outbox, "read", read)
        monkeypatch.setattr(runtime.outbox, "entries", AsyncMock(side_effect=AssertionError("Full history scan")))
        for _ in range(2):
            assert [row.id for row in await runtime.outbox.pending()] == [pending.id]
        assert read.await_count == 2
        assert all(call.args == (pending.id,) for call in read.await_args_list)
        await runtime.outbox.deliver(pending.id)
        read.reset_mock()
        assert not await runtime.outbox.pending()
        read.assert_not_awaited()


@pytest.mark.asyncio
async def test_outbox_rebuild_retries_a_repaired_pending_file(tmp_path):
    async with running_system(tmp_path) as (manager, context, _):
        await emit_notification(manager, context)
        runtime = await manager.resolve("monitor")
        reference = NotificationRef.from_record("monitor", "daily/2026-12-01/monitor_120000.md", manager.now())
        pending = await runtime.outbox.prepare_reference(reference)
        path = runtime.outbox.path(pending.id)
        original = path.read_bytes()
        path.write_text("{")
    async with running_system(tmp_path) as (manager, _, _):
        runtime = await manager.resolve("monitor")
        assert not await runtime.outbox.pending() and pending.id in runtime.outbox.issues
        path.write_bytes(original)
        assert [row.id for row in await runtime.outbox.pending()] == [pending.id]
        assert not runtime.outbox.issues
        path.unlink()
        assert not await runtime.outbox.pending()


@pytest.mark.asyncio
async def test_cancelled_outbox_publication_remains_recoverable(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (manager, context, _):
        await emit_notification(manager, context)
        runtime = await manager.resolve("monitor")
        reference = NotificationRef.from_record("monitor", "daily/2026-12-01/monitor_120000.md", manager.now())

        async def persisted_then_cancelled(write, *args, **kwargs):
            await asyncio.to_thread(write, *args, **kwargs)
            raise asyncio.CancelledError

        with monkeypatch.context() as patch:
            patch.setattr("reme.components.proactive.outbox.base.complete_in_thread", persisted_then_cancelled)
            with pytest.raises(asyncio.CancelledError):
                await runtime.outbox.prepare_reference(reference)
        pending = await runtime.outbox.pending()
        assert len(pending) == 1 and pending[0].notification == reference
        await runtime.outbox.deliver(pending[0].id)
        assert not await runtime.outbox.pending()


@pytest.mark.asyncio
async def test_committed_input_recovers_missing_sender_outbox_after_restart(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (
        manager,
        context,
        _,
    ):
        runtime = await manager.resolve("monitor")
        monkeypatch.setattr(runtime.outbox, "prepare_reference", AsyncMock(side_effect=OSError("disk unavailable")))
        ref = await emit_notification(manager, context)
        assert not await runtime.inbox.pending_ids() and runtime.delivery_error
        assert not await context.components["agent_runtime"]["Remy"].inbox.pending_ids()
    async with running_system(tmp_path) as (manager, context, wrapper):
        runtime = await manager.resolve("monitor")
        await runtime.recover_handoffs()
        assert await context.components["agent_runtime"]["Remy"].inbox.pending_ids() == {ref.id}
        assert not runtime.delivery_error and not wrapper.turns
        await runtime.recover_handoffs()
        assert len(await runtime.outbox.entries()) == 1


@pytest.mark.parametrize("stage", ["native_response", "sender_status", "receiver_ack"])
@pytest.mark.asyncio
async def test_native_side_effect_recovers_before_another_model_decision(tmp_path, monkeypatch, stage):
    async with running_system(tmp_path) as (manager, context, wrapper):
        ref = await emit_notification(manager, context)
        chat = context.components["agent_runtime"]["Remy"]
        if stage == "native_response":
            append = wrapper.append_session

            async def lost(*args, **kwargs):
                await append(*args, **kwargs)
                raise OSError("lost native response")

            monkeypatch.setattr(wrapper, "append_session", lost)
        elif stage == "sender_status":
            save = chat.outbox.save

            async def lost(row):
                if row.status == "sent":
                    raise OSError("status disk write failed")
                return await save(row)

            monkeypatch.setattr(chat.outbox, "save", lost)
        else:
            monkeypatch.setattr(chat.inbox, "ack", AsyncMock(side_effect=OSError("receiver ack failed")))

        async def reply(_query, **options):
            return await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                action="send",
                content="Result",
                **options["injected_job_kwargs"],
            )

        monkeypatch.setattr(wrapper, "reply", reply)
        with pytest.raises(OSError):
            await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(
                priority="P1",
                msg_ids=[ref.id],
            )
        assert ref.id in await chat.inbox.pending_ids()
        messages = {name: list(rows) for name, rows in wrapper.messages.items()}
    async with running_system(tmp_path) as (_, context, wrapper):
        wrapper.messages = messages
        chat = context.components["agent_runtime"]["Remy"]
        await chat.recover_deliveries()
        assert not await chat.inbox.pending_ids()
        assert (await chat.inbox.processed(ref.id)).metadata["decision"] == "send"
        assert (await chat.outbox.entries())[0].status == "acknowledged"
        assert sum(len(rows) for rows in wrapper.messages.values()) == 1 and not wrapper.turns


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("priority", ["P0", "P1"])
@pytest.mark.asyncio
async def test_uncertain_dispatch_stays_reserved_until_the_original_native_message_appears(
    tmp_path,
    monkeypatch,
    restart,
    priority,
):
    async def reconcile(context, wrapper, references, accepted):
        chat = context.components["agent_runtime"]["Remy"]
        identifiers = {reference.id for reference in references}
        inference = AsyncMock()
        monkeypatch.setattr(wrapper, "reply", inference)
        assert await chat.recover_deliveries() == identifiers
        delivery = (await chat.outbox.entries())[0]
        assert delivery.status == "dispatching"
        views = AgentViews(AgentSessionStep(app_context=context, agent_runtime="Remy"))
        assert (await views.read_reminder("Remy", references[0].record_path))["chat_message_ids"] == []
        with pytest.raises(ValueError, match="no retained source"):
            await views.read_reminder("Remy", PROACTIVE_MESSAGE_ID_PREFIX + delivery.message_id)
        monkeypatch.setattr(
            wrapper,
            "append_session",
            AsyncMock(side_effect=SessionAppendRejected("Session changed before appending")),
        )
        with pytest.raises(SessionAppendRejected):
            await chat.outbox.deliver(delivery.id)
        assert (await chat.outbox.entries())[0].status == "dispatching"
        with pytest.raises(RuntimeError, match="recovery"):
            await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(
                priority=priority,
                msg_ids=[references[0].id],
            )
        inference.assert_not_awaited()
        session = (await chat.current_session()).session_id
        wrapper.messages[session].extend(accepted)
        assert not await chat.recover_deliveries()
        assert not await chat.inbox.pending_ids()
        assert (await chat.outbox.entries())[0].status == "acknowledged"
        assert len(wrapper.messages[session]) == 1

    async with running_system(tmp_path) as (manager, context, wrapper):
        references = [await emit_notification(manager, context, suffix=index, priority=priority) for index in range(2)]
        chat = context.components["agent_runtime"]["Remy"]
        session = await chat.ensure_session(chat.session_options())
        if priority == "P0":
            read = wrapper.read_session

            async def active(identifier):
                return (await read(identifier)).model_copy(update={"last_turn_id": "foreground"})

            monkeypatch.setattr(wrapper, "read_session", active)
            wrapper.states[session] = "active"
        accepted = []

        async def accept_then_timeout(_session_id, content, *, message_id, role, **options):
            assert options["delivery"] == ("immediate" if priority == "P0" else "idle")
            assert (await chat.outbox.entries())[0].status == "dispatching"
            accepted.append(SessionMessage(id=message_id, role=role, content=content))
            raise TimeoutError("Native queue accepted the reply; persistence is not visible yet")

        monkeypatch.setattr(wrapper, "append_session", accept_then_timeout)
        async with chat.notification_turn(
            session,
            priority,
            [reference.id for reference in references],
            format_item=lambda item: item["message"],
        ) as turn:
            with pytest.raises(TimeoutError):
                await chat.submit_reply(turn.id, "send", "Combined reminder")
        messages = {name: list(rows) for name, rows in wrapper.messages.items()}
        if not restart:
            await reconcile(context, wrapper, references, accepted)
    if restart:
        async with running_system(tmp_path) as (_, context, wrapper):
            wrapper.messages = messages
            await reconcile(context, wrapper, references, accepted)


@pytest.mark.asyncio
async def test_native_guard_rejection_releases_the_batch_for_a_new_decision(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (manager, context, wrapper):
        reference = await emit_notification(manager, context)
        chat = context.components["agent_runtime"]["Remy"]
        monkeypatch.setattr(
            wrapper,
            "append_session",
            AsyncMock(side_effect=SessionAppendRejected("Session changed before appending")),
        )
        async with chat.notification_turn(
            await chat.ensure_session(chat.session_options()),
            "P1",
            [reference.id],
            format_item=lambda item: item["message"],
        ) as turn:
            with pytest.raises(SessionAppendRejected):
                await chat.submit_reply(turn.id, "send", "Stale reply")
        assert (await chat.outbox.entries())[0].status == "aborted"
        assert not await chat.recover_deliveries()
        assert await chat.inbox.pending_ids() == {reference.id}


@pytest.mark.asyncio
async def test_validation_failure_before_dispatch_can_be_reassessed(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (manager, context, wrapper):
        reference = await emit_notification(manager, context)
        chat = context.components["agent_runtime"]["Remy"]
        append = AsyncMock()
        monkeypatch.setattr(wrapper, "append_session", append)
        validate = chat._validate_turn
        checks = 0

        async def invalidate(turn):
            nonlocal checks
            checks += 1
            if checks == 2:
                raise RuntimeError("Decision expired before native dispatch")
            await validate(turn)

        monkeypatch.setattr(chat, "_validate_turn", invalidate)
        async with chat.notification_turn(
            await chat.ensure_session(chat.session_options()),
            "P1",
            [reference.id],
            format_item=lambda item: item["message"],
        ) as turn:
            with pytest.raises(RuntimeError, match="expired"):
                await chat.submit_reply(turn.id, "send", "Unsent reply")
        append.assert_not_awaited()
        assert (await chat.outbox.entries())[0].status == "prepared"
        assert not await chat.recover_deliveries()
        assert (await chat.outbox.entries())[0].status == "aborted"
        assert await chat.inbox.pending_ids() == {reference.id}


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["task", "chat"])
async def test_repaired_terminal_outbox_record_clears_agent_health_error(tmp_path, monkeypatch, owner):
    async with running_system(tmp_path) as (manager, context, wrapper):
        ref = await emit_notification(manager, context)
        runtime = await manager.resolve("monitor")
        if owner == "chat":

            async def send(_query, **options):
                return await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                    action="send",
                    content="Result",
                    **options["injected_job_kwargs"],
                )

            monkeypatch.setattr(wrapper, "reply", send)
            await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(
                priority="P1",
                msg_ids=[ref.id],
            )
            runtime = context.components["agent_runtime"]["Remy"]
        delivery = (await runtime.outbox.entries())[0]
        path = runtime.outbox.path(delivery.id)
        original = path.read_bytes()
        path.write_text("{")
        await runtime.outbox.entries()
        views = AgentViews(AgentSessionStep(app_context=context, agent_runtime="Remy"))
        assert (await views.view(runtime.name)).status == "error"
        path.write_bytes(original)
        assert (await views.view(runtime.name)).status == "idle"
        assert not runtime.outbox.issues
        assert not await runtime.outbox.pending()
        assert path.read_bytes() == original


@pytest.mark.asyncio
async def test_full_receiver_does_not_lose_committed_results_or_block_existing_consumer(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (manager, context, wrapper):
        chat = context.components["agent_runtime"]["Remy"]
        chat.inbox.max_pending_items = 1
        first = await emit_notification(manager, context)
        second = await emit_notification(manager, context, suffix=1)
        runtime = await manager.resolve("monitor")
        assert runtime.delivery_error and not await runtime.inbox.pending_ids()

        async def skip(_query, **options):
            return await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                action="skip",
                **options["injected_job_kwargs"],
            )

        monkeypatch.setattr(wrapper, "reply", skip)
        await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(priority="P1", msg_ids=[first.id])
        await runtime.recover_handoffs()
        assert await chat.inbox.pending_ids() == {second.id} and not runtime.delivery_error
        await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(
            priority="P1",
            msg_ids=[second.id],
        )
        assert not await chat.inbox.pending_ids()


@pytest.mark.parametrize("uncertain", ["read_error", "missing_message"])
@pytest.mark.asyncio
async def test_unresolved_native_delivery_reserves_its_notifications_before_partial_rebatch(
    tmp_path,
    monkeypatch,
    uncertain,
):
    async with running_system(tmp_path) as (manager, context, wrapper):
        first = await emit_notification(manager, context)
        second = await emit_notification(manager, context, suffix=1)
        chat = context.components["agent_runtime"]["Remy"]
        ack = chat.inbox.ack
        monkeypatch.setattr(chat.inbox, "ack", AsyncMock(side_effect=OSError("ack unavailable")))

        async def send(_query, **options):
            return await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                action="send",
                content="Combined result",
                **options["injected_job_kwargs"],
            )

        monkeypatch.setattr(wrapper, "reply", send)
        process = ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")
        with pytest.raises(OSError, match="ack unavailable"):
            await process(priority="P1", msg_ids=[first.id, second.id])
        monkeypatch.setattr(chat.inbox, "ack", ack)
        session = (await chat.current_session()).session_id
        native = list(wrapper.messages[session])
        read = wrapper.read_session
        probes = 0

        async def uncertain_snapshot(identifier):
            nonlocal probes
            probes += 1
            if probes == 1:
                if uncertain == "read_error":
                    raise OSError("native history temporarily unavailable")
                return (await read(identifier)).model_copy(update={"messages": []})
            return await read(identifier)

        monkeypatch.setattr(wrapper, "read_session", uncertain_snapshot)
        inference = AsyncMock(side_effect=send)
        monkeypatch.setattr(wrapper, "reply", inference)
        with pytest.raises(RuntimeError, match="recovery"):
            await process(priority="P1", msg_ids=[first.id])
        inference.assert_not_awaited()
        assert wrapper.messages[session] == native
        assert await chat.inbox.pending_ids() == {first.id, second.id}
        monkeypatch.setattr(wrapper, "read_session", read)
        await chat.recover_deliveries()
        assert not await chat.inbox.pending_ids()
        assert (await chat.outbox.entries())[0].status == "acknowledged"
