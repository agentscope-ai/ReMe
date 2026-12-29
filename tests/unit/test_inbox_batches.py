"""Verify admission, snapshot boundaries, receipts and oversized inputs through real agent tools."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from native_cases import invoke, storage_components

from reme.core.services.output import tool_content
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.schema import Page

pytestmark = pytest.mark.usefixtures("review_plugin")


def application(make_app, storage="local", *, jobs=None, **policy):
    return make_app(
        "default",
        plugins=["test-review"],
        jobs=jobs or {},
        components={
            **storage_components(storage),
            "context_agent": {
                "review": {
                    "backend": "review",
                    "agent_wrapper": "default",
                    "job_tools": ["read_inbox", "shell"],
                    "inbox": policy,
                }
            },
        },
    )


async def deliver(agent, items, cursor=1):
    page = Page(items=items, next_cursor={"id": cursor})
    feed = SimpleNamespace(name="test", fetch=AsyncMock(return_value=page))
    assert await agent.inbox.collect(feed) == len(items)


async def test_oldest_entry_triggers_after_restart(make_app, monkeypatch):
    now = 1000
    monkeypatch.setattr("reme.plugins.context.components.inbox.batch.time", lambda: now)
    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")
        await deliver(agent, [{"id": 1}])
        assert await agent.run() == "skipped"
        now += 3599
        await deliver(agent, [{"id": 2}], 2)
        assert await agent.run() == "skipped"

    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")

        async def reply(query, *, injected_job_kwargs):
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            assert result.answer == {"items": [{"id": 1}, {"id": 2}]}
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        now += 1
        assert await agent.run() == "completed"
        assert not await agent.inbox.has_pending()


async def test_snapshot_excludes_arrivals_and_acknowledges_each_batch(make_app, storage):
    async with application(make_app, storage) as app:
        agent = await app.component("context_agent", "review")
        messages = [{"id": i} for i in range(13)]
        await deliver(agent, messages[:12])
        seen = []
        attempts = []

        async def reply(query, *, injected_job_kwargs):
            if attempts:
                assert not (await invoke(app, "read_inbox", **attempts[-1])).success
            else:
                await deliver(agent, messages[12:], 2)
                assert await agent.run() == "skipped"
            attempts.append(injected_job_kwargs)
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            assert result.answer == (await invoke(app, "read_inbox", **injected_job_kwargs)).answer
            ready = (await agent.inbox.state())["ready"]
            assert [r["item"] for r in ready] == messages[len(seen) :]
            seen.extend(result.answer["items"])
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert len(attempts) == 3 and seen == messages[:12]
        assert not (await invoke(app, "read_inbox", **attempts[-1])).success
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
        result = await invoke(app, "read_inbox", **injected_job_kwargs)
        calls.append(result.answer["items"])
        return {"status": "failed" if 2 <= len(calls) <= 4 else "completed"}

    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")
        await deliver(agent, messages)
        agent.agent_wrapper.reply = reply
        assert await agent.run() == "failed"
        assert calls == [messages[:5], messages[5:], messages[5:], messages[5:]]
    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")
        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert len(calls) == 5 and calls[-1] == messages[5:]
        assert not await agent.inbox.has_pending()


async def test_byte_limit_includes_utf8_and_json_escaping(make_app):
    messages = [{"text": '测试"\n' * 1000, "n": i} for i in range(10)]
    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")
        await deliver(agent, messages)
        batches = []

        async def reply(query, *, injected_job_kwargs):
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            assert len(tool_content(result)[0].encode()) <= 32768
            batches.append(result.answer["items"])
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert list(map(len, batches)) == [3, 3, 3, 1]
        assert [item for batch in batches for item in batch] == messages


@pytest.mark.parametrize("shell", [{"read_paths": ["plugin_dir"]}, {"commands": ["head"]}])
async def test_message_parts_obey_the_executing_shell_permissions(make_app, shell):
    step = {"backend": "fs_shell_step", "read_paths": ["resource_dir"], **shell}
    async with application(make_app, jobs={"shell": {"steps": [step]}}, min_items=1) as app:
        agent = await app.component("context_agent", "review")
        await deliver(agent, [{"text": "x" * 40000}])

        async def reply(query, *, injected_job_kwargs):
            with agent.agent_wrapper._invocation({"injected_job_kwargs": injected_job_kwargs}) as options:
                tools = {tool.name: tool for tool in options["bound_tools"]}
                batch = await tools["read_inbox"].invoke({})
                first = batch.answer["parts"][0]
                denied = await tools["shell"].invoke(first)
                assert not denied.success and denied.metadata["reme_shell"]["error"]["code"] == "permission_denied"
                return {"status": "interrupted"}

        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        assert await agent.run() == "interrupted"
        agent.agent_wrapper.reply.assert_awaited_once()
        assert await agent.inbox.has_pending()


async def test_unreadable_message_parts_remain_pending(make_app):
    async with application(make_app, min_items=1) as app:
        agent = await app.component("context_agent", "review")
        await deliver(agent, [{"text": "x" * 40000}])
        agent.agent_wrapper.reply = AsyncMock(return_value={"status": "completed"})
        with pytest.raises(FileSystemError, match="not authorized"):
            await agent.run(allowed=["remefs://plugin/review"])
        agent.agent_wrapper.reply.assert_not_awaited()
        assert await agent.inbox.has_pending()

        assert await agent.run(allowed=["remefs://plugin/review", "remefs://resource"]) == "completed"
        assert not await agent.inbox.has_pending()


async def test_large_message_parts_are_read_only_and_expire_on_retry(make_app, storage):
    messages = [{"text": "进展🍀" * 9000}]
    async with application(make_app, storage, min_items=1) as app:
        agent = await app.component("context_agent", "review")
        await deliver(agent, messages)
        attempts = []

        async def reply(query, *, injected_job_kwargs):
            with agent.agent_wrapper._invocation({"injected_job_kwargs": injected_job_kwargs}) as options:
                tools = {tool.name: tool for tool in options["bound_tools"]}

                async def shell(cmd):
                    return await tools["shell"].invoke({"cmd": cmd})

                result = await tools["read_inbox"].invoke({})
                description = tools["read_inbox"].description
                assert "parts" in description and "`shell`" in description
                cmds = [p["cmd"] for p in result.answer["parts"]]
                assert len(cmds) == 3
                if attempts:
                    assert not (await shell(attempts[0][0])).success
                attempts.append(cmds)
                write = "echo update > remefs://plugin/review/note.md"
                assert (await shell(write)).success
                assert (await shell(cmds[0] + " | head")).success
                assert not (await shell(f"echo bad > {cmds[0].split()[-1]}")).success
                if len(attempts) == 1:
                    assert (await shell(cmds[0])).success
                    return {"status": "failed"}
                chunks = []
                for cmd in cmds:
                    part = await shell(cmd)
                    assert part.success, part.answer
                    assert len(part.answer.encode()) <= 32768
                    chunks.append(part.answer)
                assert json.loads("".join(chunks)) == {"items": messages}
                return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        assert await agent.run() == "completed"
        assert len(attempts) == 2
        assert not await agent.inbox.has_pending()
        assert not (await invoke(app, "shell", cmd=attempts[-1][0])).success


@pytest.mark.parametrize(
    "options", [{"batch_size": 6}, {"batch_max_bytes": 32769}, {"min_items": 0}, {"max_wait_seconds": False}]
)
async def test_invalid_batch_policy_is_rejected(make_app, options):
    with pytest.raises(ValueError, match=rf"components\.context_agent\.review\.settings\.inbox\.{next(iter(options))}"):
        application(make_app, **options)


async def test_disabled_during_second_batch_keeps_unfinished_work(make_app):
    messages = [{"id": i} for i in range(10)]
    async with application(make_app, batch_size=3) as app:
        agent = await app.component("context_agent", "review")
        await deliver(agent, messages)
        seen = []
        started = asyncio.Event()

        async def reply(query, *, injected_job_kwargs):
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            seen.append(result.answer["items"])
            if len(seen) == 2:
                started.set()
                await asyncio.Event().wait()
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        async with asyncio.timeout(10):
            running = asyncio.create_task(agent.run())
            await started.wait()
            await agent.control.switch(False)
            assert await running == "disabled"
        assert [r["item"] for r in (await agent.inbox.state())["ready"]] == messages[3:]
        assert agent.active is agent.control.running is None
        await agent.control.switch(True)
        assert await agent.run() == "completed"
        assert seen == [messages[:3], messages[3:6], messages[3:6], messages[6:9], messages[9:]]


async def test_pending_status_waits_for_acknowledgement(make_app, monkeypatch):
    from reme.plugins.file_system.runtime import records

    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")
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


@pytest.mark.parametrize("when", ["before", "retry", "conflict"])
async def test_correction_keeps_the_whole_batch_for_a_fresh_read(make_app, monkeypatch, storage, when):
    from reme.plugins.file_system.runtime import records

    original = [{"status": "first"}, {"status": "preparing"}]
    corrected = [original[0], {"status": "cancelled"}]
    seen = []

    async def reply(query, *, injected_job_kwargs):
        batch = await invoke(app, "read_inbox", **injected_job_kwargs)
        seen.append(batch.answer["items"])
        return {"status": "completed"}

    def correct(state):
        state["ready"][1]["item"]["status"] = "cancelled"

    async with application(make_app, storage, min_items=1) as app:
        agent = await app.component("context_agent", "review")
        inbox = agent.inbox
        await deliver(agent, original)
        refs = (await inbox.state())["ready"]
        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        save = records.save
        ack = inbox.ack
        attempts = []

        async def acknowledge(batch):
            attempts.append(batch)
            if len(attempts) == 1 and when != "conflict":
                await inbox.update_state(correct)
                if when == "retry":
                    raise OSError("interrupted before commit")
            await ack(batch)

        async def race(files, path, data, previous):
            if when == "conflict" and path == inbox.state_path and not data["ready"]:
                # Another writer wins after the callback ran. update_json must
                # validate the whole selection again against the winning version.
                current = json.loads(previous.data)
                correct(current)
                await save(files, path, current, previous)
            return await save(files, path, data, previous)

        monkeypatch.setattr(inbox, "ack", acknowledge)
        monkeypatch.setattr(records, "save", race)
        with pytest.raises(PermissionError, match="changed"):
            await agent.run()
        agent.agent_wrapper.reply.assert_awaited_once()
        assert attempts == [refs] * (2 if when == "retry" else 1)
        with pytest.raises(ValueError, match="changed"):
            await inbox.read(refs)
        assert seen == [original]

    async with application(make_app, storage, min_items=1) as app:
        agent = await app.component("context_agent", "review")
        state = await agent.inbox.state()
        assert state["cursors"] == {"test": {"id": 1}}
        assert [r["id"] for r in state["ready"]] == [r["id"] for r in refs]
        assert await agent.inbox.read(state["ready"]) == corrected
        agent.agent_wrapper.reply = AsyncMock(side_effect=reply)
        assert await agent.run() == "completed"
        assert seen == [original, corrected] and not await agent.inbox.has_pending()


async def test_ack_ignores_queue_metadata_and_other_arrivals(make_app, storage):
    async with application(make_app, storage, min_items=1) as app:
        agent = await app.component("context_agent", "review")
        inbox = agent.inbox
        message = {"status": "preparing", "details": {"quantity": 1}}
        await deliver(agent, [message])
        refs = (await inbox.state())["ready"]
        await deliver(agent, [{"status": "new"}], 2)

        def update(state):
            state["last_poll"] = 42
            state["ready"][0].update(queued_at=0, admitted=True, item=dict(reversed(message.items())))

        await inbox.update_state(update)
        assert await inbox.read(refs) == [message]
        await inbox.ack(refs)
        state = await inbox.state()
        assert state["last_poll"] == 42 and state["cursors"]["test"]["id"] == 2
        assert [r["item"] for r in state["ready"]] == [{"status": "new"}]


@pytest.mark.parametrize("change", ["missing", "duplicate", "type"])
async def test_ambiguous_or_changed_selection_cannot_record_partial_receipts(make_app, monkeypatch, change):
    async with application(make_app) as app:
        agent = await app.component("context_agent", "review")
        inbox = agent.inbox
        await deliver(agent, [{"index": 0}, {"index": 1}])
        refs = (await inbox.state())["ready"]

        def edit(state):
            ready = state["ready"]
            if change == "missing":
                ready.pop()
            elif change == "duplicate":
                ready.append(ready[-1])
            else:
                ready[-1]["item"]["index"] = True

        await inbox.update_state(edit)
        before = await inbox.state()
        monkeypatch.setattr(inbox, "record_ack", lambda *_: pytest.fail("partial receipt"))
        with pytest.raises(PermissionError, match="changed"):
            await inbox.ack(refs)
        assert await inbox.state() == before


async def test_full_inbox_can_drain_without_admitting_new_arrivals(make_app, storage):
    from reme.core.schema.file_system_error import FileSystemError

    async with application(make_app, storage) as app:
        agent = await app.component("context_agent", "review")
        box = agent.inbox
        await deliver(agent, [{"n": n} for n in range(6)])
        before = await box.state()
        size = len(json.dumps(before, separators=(",", ":")).encode())
        box.file_system.limits = box.file_system.limits.model_copy(update={"max_file_bytes": size})
        refs = (await box.snapshot(lambda item: "one"))["one"]
        assert len(refs) == 6 and await box.state() == before
        feed = SimpleNamespace(name="test", fetch=AsyncMock(return_value=Page(items=[{"n": 6}], next_cursor={"id": 2})))
        with pytest.raises(FileSystemError):
            await box.collect(feed)
        assert await box.state() == before
        await box.ack(refs[:5])
        assert await box.collect(feed) == 1

    async with application(make_app, storage) as app:
        box = (await app.component("context_agent", "review")).inbox
        assert not await box.snapshot(lambda item: "other")
        tail = (await box.snapshot(lambda item: "one"))["one"]
        assert [row["item"] for row in tail] == [{"n": 5}]
        await box.ack(tail)
        assert not await box.snapshot(lambda item: "one")
        (arrival,) = (await box.state())["ready"]
        assert arrival["item"] == {"n": 6} and "admitted" not in arrival


async def test_enable_during_disable_preserves_the_consumer(make_app):
    async with application(make_app, min_items=1) as app, asyncio.timeout(10):
        agent = await app.component("context_agent", "review")
        await deliver(agent, [{"n": 1}])
        control = agent.control
        started, stopping, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        seen = []

        async def reply(query, *, injected_job_kwargs):
            if not started.is_set():
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopping.set()
                    await release.wait()
            result = await invoke(app, "read_inbox", **injected_job_kwargs)
            seen.extend(result.answer["items"])
            return {"status": "completed"}

        agent.agent_wrapper.reply = reply
        run = asyncio.create_task(agent.run())
        await started.wait()
        disable = asyncio.create_task(control.switch(False))
        try:
            await stopping.wait()
            await control.switch(True)
            assert await agent.run() == "skipped"
        finally:
            release.set()
        await disable
        assert await run == "disabled"
        assert control.running is control.stopping is None
        await deliver(agent, [{"n": 2}], 2)
        assert await agent.run() == "completed"
        assert seen == [{"n": 1}, {"n": 2}]


async def test_caller_cancellation_still_propagates(make_app):
    async with application(make_app, min_items=1) as app, asyncio.timeout(10):
        agent = await app.component("context_agent", "review")
        await deliver(agent, [{"n": 1}])
        started = asyncio.Event()

        async def wait(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        agent.agent_wrapper.reply = wait
        task = asyncio.create_task(agent.run())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert agent.control.running is None and await agent.inbox.has_pending()


async def test_drain_stops_inbox_schedules_and_readiness(make_app):
    async with make_app("default") as app:
        assert (await invoke(app, "health_check")).answer["ready"]
        app.drained = True
        assert app.schedules.blocked("run_auto_memory")
        assert not (await invoke(app, "health_check")).answer["ready"]


async def test_deferred_entries_keep_admission_when_the_tail_finishes_first(make_app, storage):
    async with application(make_app, storage) as app:
        agent = await app.component("context_agent", "review")
        await deliver(agent, [{"n": n} for n in range(5)])
        selected = (await agent.inbox.snapshot(lambda _: "one"))["one"]
        await deliver(agent, [{"n": 5}], 2)
        await agent.inbox.ack(selected[1:])

    async with application(make_app, storage) as app:
        box = (await app.component("context_agent", "review")).inbox
        (pending,) = (await box.snapshot(lambda _: "one"))["one"]
        assert pending["item"] == {"n": 0}
        await box.ack([pending])
        assert not await box.snapshot(lambda _: "one")
        assert [r["item"] for r in (await box.state())["ready"]] == [{"n": 5}]
