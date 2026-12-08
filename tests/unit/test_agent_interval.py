"""Interval runs use durable time inputs, round receipts and required reminders."""

# pylint: disable=missing-function-docstring

from datetime import datetime, timedelta
import re

import pytest

from reme.steps.proactive.chat.notifications import ChatNotificationsLoopStep
from reme.steps.proactive.scheduler import AgentManagerLoopStep
from .proactive_helpers import running_system


@pytest.mark.asyncio
async def test_interval_follow_up_override_retry_restart_and_finish(tmp_path, monkeypatch):
    now = datetime.fromisoformat("2026-12-06T10:00:00+08:00")
    message = "Release healthy. " + "发布记录" * 6000
    monkeypatch.setattr(
        "reme.components.proactive.runtime.base.datetime",
        type("Clock", (), {"now": staticmethod(lambda _tz: now)}),
    )
    async with running_system(tmp_path) as (manager, context, wrapper):
        manage = context.jobs["manage_proactive_runtime"]
        name = "release_watch"
        created = await manage(
            action="create",
            agent_type="interval",
            agent_name=name,
            task_description="Check the rollout and report the result when it ends.",
            interval_minutes=15,
            notify_windows=[],
        )
        assert created.success, created.answer
        assert created.answer["next_trigger_at"] == now.isoformat()
        runtime = await manager.resolve(name)
        loop = AgentManagerLoopStep(app_context=context)

        async def run_job(job, **kwargs):
            return await context.jobs[job](**kwargs)

        monkeypatch.setattr(loop, "run_job", run_job)
        control = context.jobs["control_proactive_runtime"]
        original_reply = wrapper.reply_stream
        decision, send_reminder = {"action": "reschedule", "delay_minutes": 5}, False

        async def reply(query, **options):
            assert options["job_tools"] == ["check_markdown", "control_proactive_runtime"]
            skills = {skill["name"]: skill["path"] for skill in options["skills"]}
            assert set(skills) == {"proactive-record", "plan-next-wakeup"}
            assert runtime.files.path(skills["plan-next-wakeup"]).is_file()
            token = options["injected_job_kwargs"]["_run_id"]
            if decision:
                response = await control(_agent_name=name, _run_id=token, **decision)
                assert response.success, response.answer
            path = re.search(r"write it to `([^`]+)`", query)[1]
            header = (
                f"---\nreminder_priority: P0\nreminder_message: {message}\n---\n"
                if send_reminder
                else '---\nreminder_priority: skip\nreminder_message: ""\n---\n'
            )
            runtime.files.write(runtime.files.path(path), header)
            async for chunk in original_reply(query, **options):
                yield chunk

        monkeypatch.setattr(wrapper, "reply_stream", reply)

        async def tick():
            await loop.tick_runtime(runtime, await runtime.definition())
            if runtime.worker:
                await runtime.worker

        await tick()
        assert (await manager.status(name))["next_trigger_at"] == (now + timedelta(minutes=5)).isoformat()
        now += timedelta(minutes=5)
        decision = None
        await tick()
        assert (await manager.status(name))["next_trigger_at"] == (now + timedelta(minutes=15)).isoformat()
        stale_definition = await runtime.definition()
        now += timedelta(minutes=15)
        updated = await manage(action="update", agent_name=name, next_delay_minutes=3)
        assert updated.success, updated.answer
        assert updated.answer["next_trigger_at"] == (now + timedelta(minutes=3)).isoformat()
        await loop.tick_runtime(runtime, stale_definition)
        assert runtime.worker is None and not await runtime.inbox.pending_ids()
        now += timedelta(minutes=3)
        decision = {"action": "finish"}
        await tick()
        pending = await runtime.inbox.pending_ids()
        assert len(pending) == 1 and (await manager.status(name))["waiting_reason"] == "retry_backoff"
        assert not await runtime.outbox.entries()
        now += timedelta(seconds=5)
        send_reminder = True
        await tick()
        assert not await runtime.inbox.pending_ids()
        status = await manager.status(name)
        assert status["waiting_reason"] == "completed" and status["next_trigger_at"] is None
        assert (await runtime.inbox.receipts())[-1].item_ids == list(pending)

    async with running_system(tmp_path) as (manager, context, wrapper):
        runtime = await manager.resolve(name)
        assert (await manager.status(name))["waiting_reason"] == "completed"
        await AgentManagerLoopStep(app_context=context).tick_runtime(runtime, await runtime.definition())
        assert runtime.worker is None
        notification = (await runtime.outbox.entries())[0].notification
        assert notification.required
        chat = context.components["agent_runtime"]["Remy"]
        assert len(message.encode()) > chat.inbox.claim_max_bytes
        now += timedelta(seconds=chat.notification_config.p0_delay_seconds)
        loop = ChatNotificationsLoopStep(app_context=context, agent_runtime="Remy")
        monkeypatch.setattr(loop, "run_job", run_job)
        await loop.tick()
        assert chat.notification_worker is not None
        await chat.notification_worker
        response = await context.jobs["process_chat_notifications"](priority="P0", msg_ids=[notification.id])
        assert response.success, response.answer
        assert [item.content for messages in wrapper.messages.values() for item in messages] == [message]
        assert not await chat.inbox.pending_ids() and not wrapper.turns


@pytest.mark.asyncio
async def test_one_shot_delay_survives_restart_without_enqueuing_while_paused(tmp_path, monkeypatch):
    now = datetime.fromisoformat("2026-12-06T10:00:00+08:00")
    monkeypatch.setattr(
        "reme.components.proactive.runtime.base.datetime",
        type("Clock", (), {"now": staticmethod(lambda _tz: now)}),
    )
    name = "remind_once"
    async with running_system(tmp_path) as (manager, context, _):
        result = await context.jobs["manage_proactive_runtime"](
            action="create",
            agent_name=name,
            agent_type="interval",
            first_delay_minutes=30,
            interval_minutes=None,
            task_description="Remind me to stretch.",
            enabled=False,
        )
        assert result.success, result.answer
        assert (await manager.status(name))["waiting_reason"] == "paused"
    now += timedelta(hours=1)
    async with running_system(tmp_path) as (manager, context, wrapper):
        runtime = await manager.resolve(name)
        loop = AgentManagerLoopStep(app_context=context)
        await loop.tick_runtime(runtime, await runtime.definition())
        assert not await runtime.inbox.pending_ids()
        await manager.update(name, {"enabled": True})
        assert (await manager.status(name))["next_trigger_at"] == "2026-12-06T10:30:00+08:00"
        original_reply = wrapper.reply_stream

        async def reply(query, **options):
            assert [skill["name"] for skill in options["skills"]] == ["proactive-record"]
            assert "control_proactive_runtime" not in options["job_tools"]
            path = re.search(r"write it to `([^`]+)`", query)[1]
            runtime.files.write(
                runtime.files.path(path),
                "---\nreminder_priority: P0\nreminder_message: Stretch\n---\n",
            )
            async for chunk in original_reply(query, **options):
                yield chunk

        async def run_job(job, **kwargs):
            return await context.jobs[job](**kwargs)

        monkeypatch.setattr(wrapper, "reply_stream", reply)
        monkeypatch.setattr(loop, "run_job", run_job)
        await loop.tick_runtime(runtime, await runtime.definition())
        assert runtime.worker is not None
        await runtime.worker
        assert (await manager.status(name))["waiting_reason"] == "completed"
