"""Reminder decision capabilities, source guards and native Chat delivery."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from reme.schema import SessionMessage
from reme.steps.proactive.chat import ProcessChatNotificationsStep
from reme.steps.proactive.tools import SubmitChatReplyStep
from .proactive_helpers import running_system, emit_notification


@pytest.mark.parametrize("action,content", [("send", "Update"), ("skip", None)])
@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.asyncio
async def test_fork_requires_explicit_decision_and_keeps_formal_chat_binding(
    tmp_path,
    monkeypatch,
    action,
    content,
    language,
):
    async with running_system(tmp_path, language=language) as (manager, context, wrapper):
        ref = await emit_notification(manager, context)
        path = tmp_path / ref.record_path
        before = path.read_bytes()
        chat = context.components["agent_runtime"]["Remy"]
        chat.binding.effort = "xhigh"
        if action == "skip":
            await chat.ensure_session()
            monkeypatch.setattr(chat.skills, "prepare", lambda: pytest.fail("Fork rendered the primary skills"))
            monkeypatch.setattr(chat, "session_options", lambda: pytest.fail("Fork loaded the primary skill catalog"))
        captured = {}

        async def reply(query, **options):
            captured.update(options)
            assert ref.record_path in query and "Evidence" not in query
            values = {"action": action, **({"content": content} if content else {})}
            tool = SubmitChatReplyStep(app_context=context, agent_runtime="Remy")
            first = await tool(**values, **options["injected_job_kwargs"])
            second = await tool(**values, **options["injected_job_kwargs"])
            assert first.answer == second.answer
            return {"status": "completed"}

        monkeypatch.setattr(wrapper, "reply", reply)
        response = await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(
            priority="P1",
            msg_ids=[ref.id],
        )
        assert response.success and response.answer["sent"] == (action == "send")
        assert (
            not await chat.inbox.pending_ids() and (await chat.inbox.processed(ref.id)).metadata["decision"] == action
        )
        assert path.read_bytes() == before and chat.active_turn is None
        assert captured["job_tools"] == ["submit_chat_reply"] and captured["skills"] == []
        assert all((tmp_path / spec["path"]).is_file() for spec in wrapper.created[0]["skills"])
        assert "manage_connector" not in captured["system_prompt"]
        assert "manage_connector" in wrapper.created[0]["system_prompt"]
        assert captured["fork_session"] and captured["ephemeral"] and captured["sandbox"] == "read-only"
        assert captured["effort"] == wrapper.created[0]["effort"] == "xhigh"
        assert wrapper.created[0]["job_tools"] == [
            "manage_proactive_runtime",
            "manage_connector",
            "manage_notebook",
            "manage_auto_projects",
            "location_list",
        ]
        assert len(wrapper.messages[captured["resume"]]) == (1 if action == "send" else 0)
        if action == "send":
            assert (await chat.outbox.entries())[0].status == "acknowledged"
        with pytest.raises(ValueError):
            await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                action="skip",
                **captured["injected_job_kwargs"],
            )


@pytest.mark.parametrize(
    "change,clock_time",
    [
        pytest.param("source_message", None, id="source_message"),
        pytest.param("source_priority", None, id="source_priority"),
        pytest.param("foreground", None, id="foreground"),
        pytest.param("native", None, id="native"),
        pytest.param("disabled", None, id="disabled"),
        pytest.param("deleted", None, id="deleted"),
        pytest.param("window", "2026-12-08T11:59:59.999999+08:00", id="window"),
        pytest.param("window", "2026-12-08T23:59:59.999999+08:00", id="window-before-midnight"),
        pytest.param("window", "2026-12-09T00:00:00+08:00", id="window-at-midnight"),
    ],
)
@pytest.mark.parametrize("action", ["send", "skip"])
@pytest.mark.asyncio
async def test_changed_context_prevents_stale_delivery_and_consumption(
    tmp_path,
    monkeypatch,
    change,
    clock_time,
    action,
):
    async with running_system(tmp_path) as (manager, context, wrapper):
        if clock_time is not None:
            # Disk I/O must not advance this test into its newly configured notification window.
            fixed_now = datetime.fromisoformat(clock_time)
            monkeypatch.setattr(manager, "now", lambda: fixed_now)
        ref = await emit_notification(manager, context)
        chat = context.components["agent_runtime"]["Remy"]

        async def reply(_query, **options):
            if change.startswith("source"):
                path = tmp_path / ref.record_path
                text = path.read_text()
                path.write_text(
                    (
                        text.replace("Verified result", "Changed")
                        if change == "source_message"
                        else text.replace("P1", "P0")
                    ),
                )
            elif change == "foreground":
                async with chat.chat_turn():
                    pass
            elif change == "native":
                wrapper.messages[options["resume"]].append(
                    SessionMessage(id="user", role="user", content="New instruction"),
                )
            elif change == "disabled":
                await manager.update("monitor", {"enabled": False})
            elif change == "deleted":
                await manager.delete("monitor")
            else:
                now = manager.now()
                hour = (now.hour + 1) % 24
                await manager.update(
                    "monitor",
                    {"notify_windows": [{"start": f"{hour:02}:00", "end": f"{hour:02}:01"}]},
                )
                assert not (await manager.definition("monitor")).allows_notifications(manager.now())
            return await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                action=action,
                **({"content": "Stale"} if action == "send" else {}),
                **options["injected_job_kwargs"],
            )

        monkeypatch.setattr(wrapper, "reply", reply)
        with pytest.raises(
            (RuntimeError, ValueError),
            match="Notifications are no longer eligible" if change == "window" else None,
        ):
            await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(
                priority="P1",
                msg_ids=[ref.id],
            )
        assert ref.id in await chat.inbox.pending_ids() and not (await chat.inbox.snapshot())["in_flight_count"]
        assert (
            not any(row.role == "assistant" for rows in wrapper.messages.values() for row in rows)
            and chat.active_turn is None
        )


@pytest.mark.parametrize("phase", ["setup", "inference", "no_decision"])
@pytest.mark.asyncio
async def test_failure_or_timeout_releases_claim_and_revokes_capability(tmp_path, monkeypatch, phase):
    async with running_system(tmp_path) as (manager, context, wrapper):
        ref = await emit_notification(manager, context)
        chat = context.components["agent_runtime"]["Remy"]

        async def stall(*_, **__):
            await asyncio.Event().wait()

        if phase == "setup":
            monkeypatch.setattr(wrapper, "create_session", stall)
        elif phase == "inference":
            monkeypatch.setattr(wrapper, "reply", stall)
        else:
            monkeypatch.setattr(wrapper, "reply", AsyncMock(return_value={"status": "completed"}))
        with pytest.raises((TimeoutError, RuntimeError)):
            await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy", timeout_seconds=0.03)(
                priority="P1",
                msg_ids=[ref.id],
            )
        assert ref.id in await chat.inbox.pending_ids() and not (await chat.inbox.snapshot())["in_flight_count"]
        assert chat.active_turn is None


@pytest.mark.asyncio
async def test_later_arrival_is_not_consumed_by_the_selected_decision(tmp_path, monkeypatch):
    async with running_system(tmp_path) as (manager, context, wrapper):
        ref = await emit_notification(manager, context)
        chat = context.components["agent_runtime"]["Remy"]

        async def reply(_query, **options):
            await emit_notification(manager, context, suffix=1)
            return await SubmitChatReplyStep(app_context=context, agent_runtime="Remy")(
                action="skip",
                **options["injected_job_kwargs"],
            )

        monkeypatch.setattr(wrapper, "reply", reply)
        await ProcessChatNotificationsStep(app_context=context, agent_runtime="Remy")(priority="P1", msg_ids=[ref.id])
        assert len(await chat.inbox.pending_ids()) == 1 and await chat.inbox.processed(ref.id)
