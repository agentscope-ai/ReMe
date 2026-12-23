"""Verify admission, snapshot boundaries, receipts and oversized inputs through real agent tools."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from reme.components.connector import Page
from reme.core.job_scope import agent_tool_definition

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("review_plugin")]


def application(make_app, storage="local", **policy):
    return make_app(
        "default",
        plugins=["test-review"],
        components={
            "storage": {storage: {"backend": storage}},
            "file_system": {"default": {"storage": storage}},
            "inbox": {"review": {"backend": "message", **policy}},
            "context_agent": {
                "review": {"backend": "review", "agent_wrapper": "default", "job_tools": ["read_inbox", "shell"]}
            },
        },
    )


async def deliver(agent, items, cursor=1):
    page = Page(items=items, next_cursor={"id": cursor})
    feed = SimpleNamespace(name="test", fetch=AsyncMock(return_value=page))
    assert await agent.inbox.collect(feed) == len(items)


async def test_oldest_entry_triggers_after_restart(make_app, monkeypatch):
    now = 1000
    monkeypatch.setattr("reme.components.inbox.batch.time", lambda: now)
    async with application(make_app) as app:
        agent = app.context.components["context_agent"]["review"]
        await deliver(agent, [{"id": 1}])
        assert await agent.run() == "skipped"
        now += 3599
        await deliver(agent, [{"id": 2}], 2)
        assert await agent.run() == "skipped"

    async with application(make_app) as app:
        agent = app.context.components["context_agent"]["review"]

        async def reply(query, *, injected_job_kwargs):
            result = await app.run_job("read_inbox", **injected_job_kwargs)
            assert result.answer == {"items": [{"id": 1}, {"id": 2}]}
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        now += 1
        assert await agent.run() == "completed"
        assert not await agent.inbox.has_pending()


@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_snapshot_excludes_arrivals_and_acknowledges_each_batch(make_app, storage):
    async with application(make_app, storage) as app:
        agent = app.context.components["context_agent"]["review"]
        messages = [{"id": i} for i in range(13)]
        await deliver(agent, messages[:12])
        seen = []
        attempts = []

        async def reply(query, *, injected_job_kwargs):
            if attempts:
                assert not (await app.run_job("read_inbox", **attempts[-1])).success
                assert not agent.active.opened
            else:
                await deliver(agent, messages[12:], 2)
                assert await agent.run() == "skipped"
            attempts.append(injected_job_kwargs)
            result = await app.run_job("read_inbox", **injected_job_kwargs)
            assert result.answer == (await app.run_job("read_inbox", **injected_job_kwargs)).answer
            ready = (await agent.inbox.state())["ready"]
            assert [r["item"] for r in ready] == messages[len(seen) :]
            seen.extend(result.answer["items"])
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert len(attempts) == 3 and seen == messages[:12]
        assert not (await app.run_job("read_inbox", **attempts[-1])).success
        assert await agent.run() == "skipped"
        assert [r["item"] for r in (await agent.inbox.state())["ready"]] == messages[12:]

        messages.extend({"id": i} for i in range(13, 17))
        await deliver(agent, messages[13:], 3)
        assert await agent.run() == "completed"
        assert seen == messages


async def test_failed_tail_resumes_below_threshold(make_app):
    messages = [{"id": i} for i in range(6)]
    calls = []

    async def reply(query, *, injected_job_kwargs):
        result = await app.run_job("read_inbox", **injected_job_kwargs)
        calls.append(result.answer["items"])
        return {"status": "failed" if 2 <= len(calls) <= 4 else "completed"}

    async with application(make_app) as app:
        agent = app.context.components["context_agent"]["review"]
        await deliver(agent, messages)
        agent.agent_wrapper.reply = reply
        assert await agent.run() == "failed"
        assert calls == [messages[:5], messages[5:], messages[5:], messages[5:]]
    async with application(make_app) as app:
        agent = app.context.components["context_agent"]["review"]
        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert len(calls) == 5 and calls[-1] == messages[5:]
        assert not await agent.inbox.has_pending()


async def test_byte_limit_includes_utf8_and_json_escaping(make_app):
    messages = [{"text": '测试"\n' * 1000, "n": i} for i in range(10)]
    async with application(make_app) as app:
        agent = app.context.components["context_agent"]["review"]
        await deliver(agent, messages)
        batches = []

        async def reply(query, *, injected_job_kwargs):
            result = await app.run_job("read_inbox", **injected_job_kwargs)
            assert len(result.tool_content()[0].encode()) <= 32768
            batches.append(result.answer["items"])
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert list(map(len, batches)) == [3, 3, 3, 1]
        assert [item for batch in batches for item in batch] == messages


@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_single_large_message_requires_all_read_only_parts(make_app, storage):
    messages = [{"text": "进展🍀" * 9000}]
    async with application(make_app, storage, min_items=1) as app:
        agent = app.context.components["context_agent"]["review"]
        await deliver(agent, messages)
        attempts = []

        async def reply(query, *, injected_job_kwargs):
            async def shell(cmd):
                return await app.run_job("shell", cmd=cmd, **injected_job_kwargs)

            result = await app.run_job("read_inbox", **injected_job_kwargs)
            description, _ = agent_tool_definition(app.context.jobs["read_inbox"], {})
            assert "parts" in description and "`shell`" in description
            cmds = [p["cmd"] for p in result.answer["parts"]]
            assert len(cmds) == 3
            if attempts:
                assert not (await shell(attempts[0][0])).success
            attempts.append(cmds)
            write = "echo update > remefs://plugin/review/note.md"
            assert not (await shell(write)).success
            assert not (await shell(cmds[0] + " | head")).success
            if len(attempts) == 1:
                assert (await shell(cmds[0])).success
                return {"status": "completed"}
            chunks = []
            for cmd in cmds:
                part = await shell(cmd)
                assert part.success, part.answer
                assert len(part.answer.encode()) <= 32768
                chunks.append(part.answer)
            assert json.loads("".join(chunks)) == {"items": messages}
            assert (await shell(write)).success
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert len(attempts) == 2
        assert not await agent.inbox.has_pending()
        assert not (await app.run_job("shell", cmd=attempts[-1][0])).success


@pytest.mark.parametrize(
    "options", [{"batch_size": 6}, {"batch_max_bytes": 32769}, {"min_items": 0}, {"max_wait_seconds": False}]
)
async def test_invalid_batch_policy_is_rejected(make_app, options):
    with pytest.raises(ValueError, match="Inbox batch|positive integer"):
        application(make_app, **options)


async def test_disabled_during_second_batch_keeps_unfinished_work(make_app):
    messages = [{"id": i} for i in range(10)]
    async with application(make_app, batch_size=3) as app:
        agent = app.context.components["context_agent"]["review"]
        await deliver(agent, messages)
        seen = []
        started = asyncio.Event()

        async def reply(query, *, injected_job_kwargs):
            result = await app.run_job("read_inbox", **injected_job_kwargs)
            seen.append(result.answer["items"])
            if len(seen) == 2:
                started.set()
                await asyncio.Event().wait()
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        async with asyncio.timeout(10):
            running = asyncio.create_task(agent.run())
            await started.wait()
            await agent.inbox.control.switch(False)
            assert await running == "disabled"
        assert [r["item"] for r in (await agent.inbox.state())["ready"]] == messages[3:]
        assert agent.active is agent.inbox.control.running is None
        await agent.inbox.control.switch(True)
        assert await agent.run() == "completed"
        assert seen == [messages[:3], messages[3:6], messages[3:6], messages[6:9], messages[9:]]


async def test_pending_status_waits_for_acknowledgement(make_app, monkeypatch):
    from reme.components.file_system import records

    async with application(make_app) as app:
        agent = app.context.components["context_agent"]["review"]
        await deliver(agent, [{"id": 1}])
        inbox = agent.inbox
        refs = (await inbox.state())["ready"]
        writing, resume = asyncio.Event(), asyncio.Event()
        save = records.save

        async def paused_save(*args):
            writing.set()
            await resume.wait()
            return await save(*args)

        monkeypatch.setattr(records, "save", paused_save)
        async with asyncio.timeout(5):
            ack = asyncio.create_task(inbox.ack(refs))
            await writing.wait()
            status = asyncio.create_task(inbox.has_pending())
            await asyncio.sleep(0)
            resume.set()
            await ack
            assert not await status
