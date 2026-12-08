"""Codex snapshot forks and native append acceptance while generation owns its lease."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from reme.components.agent_wrapper import CodexAgentWrapper
from reme.components.agent_wrapper.session_append import SessionAppendRejected
from . import test_agent_session_api
from . import test_codex_agent_wrapper
from .proactive_helpers import emit_notification, restore_session_reference, running_system

runtime = test_agent_session_api.runtime
codex_wrapper = test_agent_session_api.codex_wrapper
system = test_codex_agent_wrapper.system


@pytest.mark.asyncio
@pytest.mark.parametrize("ephemeral", [False, True])
async def test_created_fork_stays_loaded_until_its_first_query(system, monkeypatch, ephemeral):
    wrapper, _, server, _ = system
    source = (await wrapper.reply("Source"))["session_id"]
    child = await wrapper.create_session(resume=source, fork_session=True, ephemeral=ephemeral)
    native = test_codex_agent_wrapper._Codex.instances[0]
    assert child not in native.unsubscribed
    assert server._threads[child].pending is native.threads[child]
    read = AsyncMock(
        return_value=SimpleNamespace(
            thread=SimpleNamespace(
                id=child,
                turns=[],
                path=None,
                status=SimpleNamespace(root=SimpleNamespace(type="idle")),
            ),
        ),
    )
    monkeypatch.setattr(native._client, "thread_read", read)
    await wrapper.read_session(child)
    read.assert_awaited_once_with(child, include_turns=not ephemeral)
    monkeypatch.setattr(native, "thread_resume", AsyncMock(side_effect=AssertionError("Ephemeral fork was unloaded")))
    result = await wrapper.reply("Child query", resume=child)
    assert result["status"] == "completed" and result["session_id"] == child


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "assistant"])
async def test_immediate_append_submits_while_generation_runs_and_waits_only_for_persistence(codex_wrapper, role):
    wrapper, native = codex_wrapper
    received = asyncio.Event()
    queued = []
    request = native.client._client.request.side_effect

    async def enqueue(method, params, **kwargs):
        if method == "thread/inject_items":
            queued.append(params)
            received.set()
            return SimpleNamespace()
        return await request(method, params, **kwargs)

    native.client._client.request.side_effect = enqueue
    async with wrapper.app_server.thread("session-1"):
        native.thread.status.root.type = "active"
        pending = asyncio.create_task(
            wrapper.append_session("session-1", "queued", message_id="one", role=role, delivery="immediate"),
        )
        try:
            await asyncio.wait_for(received.wait(), 1)
            assert not pending.done() and not native.injections
            assert native.client.thread_resume.await_count == 1
            assert (await wrapper.read_session("session-1")).state.status == "active"
            await request("thread/inject_items", queued[0])
            result = await asyncio.wait_for(pending, 1)
            assert result.content == "queued" and result.role == role
            assert len(queued) == len(native.injections) == 1
            assert native.thread.status.root.type == "active"
            assert not wrapper.app_server._threads["session-1"].appends
        finally:
            native.thread.status.root.type = "idle"
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["timeout", "cancelled", "lost_receipt"])
async def test_accepted_but_unpersisted_append_is_not_resubmitted_on_retry(codex_wrapper, outcome):
    wrapper, native = codex_wrapper
    received = asyncio.Event()
    queued = []
    request = native.client._client.request.side_effect

    async def enqueue(method, params, **kwargs):
        if method == "thread/inject_items":
            queued.append(params)
            received.set()
            if outcome == "lost_receipt":
                raise OSError("lost receipt")
            return SimpleNamespace()
        return await request(method, params, **kwargs)

    native.client._client.request.side_effect = enqueue
    pending = asyncio.create_task(
        wrapper.append_session("session-1", "once", message_id="one", delivery="immediate", timeout=0.1),
    )
    await asyncio.wait_for(received.wait(), 1)
    if outcome == "cancelled":
        pending.cancel()
    error = {"timeout": TimeoutError, "cancelled": asyncio.CancelledError, "lost_receipt": OSError}[outcome]
    with pytest.raises(error):
        await pending
    assert "reme-proactive-one" in wrapper.app_server._threads["session-1"].appends
    restarted = CodexAgentWrapper(app_context=wrapper.app_context)
    try:
        with pytest.raises(ValueError, match="different content"):
            await restarted.append_session("session-1", "different", message_id="one", delivery="immediate")
        retry = asyncio.create_task(
            restarted.append_session(
                "session-1",
                "once",
                message_id="one",
                delivery="immediate",
                expected_revision="stale",
            ),
        )
        try:
            await asyncio.sleep(0.02)
            assert not retry.done() and len(queued) == 1
            await request("thread/inject_items", queued[0])
            message = await asyncio.wait_for(retry, 1)
            assert message.content == "once" and len(queued) == 1
        finally:
            retry.cancel()
            await asyncio.gather(retry, return_exceptions=True)
    finally:
        await restarted.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [-32600, -32601, -32602])
@pytest.mark.parametrize("priority", ["P0", "P1"])
async def test_native_rejection_releases_the_notification_for_a_new_decision(codex_wrapper, tmp_path, code, priority):
    from openai_codex import InternalRpcError

    wrapper, native = codex_wrapper
    async with running_system(tmp_path) as (manager, context, _):
        reference = await emit_notification(manager, context, priority=priority)
        chat = context.components["agent_runtime"]["Remy"]
        chat.agent_wrapper = chat.outbox.wrapper = wrapper
        restore_session_reference(chat, "session-1")
        native.thread.status.root.type = "active" if priority == "P0" else "idle"
        request = native.client._client.request.side_effect

        async def reject(method, params, **kwargs):
            if method == "thread/inject_items":
                raise InternalRpcError(code, "invalid request")
            return await request(method, params, **kwargs)

        native.client._client.request.side_effect = reject
        async with chat.notification_turn(
            "session-1",
            priority,
            [reference.id],
            format_item=lambda item: item["message"],
        ) as turn:
            with pytest.raises(SessionAppendRejected) as error:
                await chat.submit_reply(turn.id, "send", "Result")
        assert not wrapper.app_server._threads["session-1"].appends
        assert (await chat.outbox.entries())[0].status == "aborted"
        assert error.value.__cause__.code == code
        assert not await chat.recover_deliveries()
        assert await chat.inbox.pending_ids() == {reference.id}

        native.client._client.request.side_effect = request
        async with chat.notification_turn(
            "session-1",
            priority,
            [reference.id],
            format_item=lambda item: item["message"],
        ) as turn:
            await chat.submit_reply(turn.id, "send", "Result")
        assert not await chat.inbox.pending_ids()
        assert len(native.injections) == 1
        assert sorted(row.status for row in await chat.outbox.entries()) == ["aborted", "acknowledged"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["internal", "transport"])
async def test_uncertain_native_failure_keeps_the_notification_reserved_until_persistence(
    codex_wrapper,
    tmp_path,
    failure,
):
    from openai_codex import InternalRpcError

    wrapper, native = codex_wrapper
    async with running_system(tmp_path) as (manager, context, _):
        reference = await emit_notification(manager, context)
        chat = context.components["agent_runtime"]["Remy"]
        chat.agent_wrapper = chat.outbox.wrapper = wrapper
        restore_session_reference(chat, "session-1")
        request = native.client._client.request.side_effect
        queued = []
        error = InternalRpcError(-32603, "internal error") if failure == "internal" else OSError("lost receipt")

        async def lose_receipt(method, params, **kwargs):
            if method == "thread/inject_items":
                queued.append(params)
                raise error
            return await request(method, params, **kwargs)

        native.client._client.request.side_effect = lose_receipt
        async with chat.notification_turn(
            "session-1",
            "P1",
            [reference.id],
            format_item=lambda item: item["message"],
        ) as turn:
            with pytest.raises(type(error)):
                await chat.submit_reply(turn.id, "send", "Result")
        assert wrapper.app_server._threads["session-1"].appends
        assert (await chat.outbox.entries())[0].status == "dispatching"
        assert await chat.recover_deliveries() == {reference.id}
        await request("thread/inject_items", queued[0])
        assert not await chat.recover_deliveries()
        assert not await chat.inbox.pending_ids()
        assert (await chat.outbox.entries())[0].status == "acknowledged"
        assert len(queued) == len(native.injections) == 1


@pytest.mark.asyncio
async def test_immediate_append_restores_an_unloaded_session(codex_wrapper):
    wrapper, native = codex_wrapper
    native.thread.status.root.type = "notLoaded"

    async def resume(_session_id, **_options):
        native.thread.status.root.type = "idle"
        return native.handle

    native.client.thread_resume.side_effect = resume
    message = await wrapper.append_session("session-1", "restored", message_id="one", delivery="immediate")
    assert message.content == "restored"
    native.client.thread_resume.assert_awaited_once()
    assert len(native.injections) == 1


@pytest.mark.asyncio
async def test_simultaneous_immediate_appends_share_retry_identity(codex_wrapper):
    wrapper, native = codex_wrapper
    messages = await asyncio.gather(
        *(wrapper.append_session("session-1", "once", message_id="one", delivery="immediate") for _ in range(3)),
    )
    assert messages[0] == messages[1] == messages[2]
    assert len(native.injections) == 1


@pytest.mark.asyncio
async def test_pending_receipts_survive_loaded_thread_pruning(codex_wrapper):
    wrapper, native = codex_wrapper
    native.client._client.request.side_effect = AsyncMock(return_value=SimpleNamespace())
    with pytest.raises(TimeoutError):
        await wrapper.append_session("session-1", "queued", message_id="one", delivery="immediate", timeout=0.05)
    await wrapper.app_server._prune_threads(native.client)
    assert "reme-proactive-one" in wrapper.app_server._threads["session-1"].appends
