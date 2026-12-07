"""QA-count and elapsed-time triggers over durable, independently consumed events."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from reme.schema import Event
from .proactive_helpers import running_system, runtime_config
from .test_memory_dream import reply_end


def dream_config(**kwargs):
    return {**runtime_config("auto_dream_personal", name="dream"), **kwargs}


def event(index, turns=()):
    return Event(
        id=f"input-{index}",
        event_ts=datetime(2020, 1, 1, tzinfo=timezone.utc),
        source="codex_dialogue",
        description="New dialogue",
        completed_turn_ids=list(turns),
    )


@pytest.mark.asyncio
async def test_turns_are_unique_and_threshold_is_strict(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[dream_config()]) as (manager, _, _):
        runtime = await manager.resolve("dream")
        definition = await runtime.definition()
        await manager.append_events("dream", [event(1, [f"turn-{i}" for i in range(20)])])
        await manager.append_events("dream", [event(2, ["turn-0"]), event(3)])
        snapshot = await runtime.inbox.snapshot()
        anchor = datetime.fromisoformat(snapshot["oldest_received_at"])
        monkeypatch.setattr(runtime, "now", lambda: anchor + timedelta(minutes=1))
        assert snapshot["pending_count"] == 3 and snapshot["pending_turns"] == 20
        assert runtime.waiting_state(definition, snapshot)[0] == "waiting_batch"
        await manager.append_events("dream", [event(4, ["turn-20"])])
        assert runtime.waiting_state(definition, await runtime.inbox.snapshot())[0] is None


@pytest.mark.asyncio
async def test_first_interval_uses_admission_time_and_never_runs_empty(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[dream_config()]) as (manager, _, _):
        runtime = await manager.resolve("dream")
        definition = await runtime.definition()
        assert runtime.waiting_state(definition, await runtime.inbox.snapshot())[0] == "waiting_input"
        await manager.append_events("dream", [event(1)])
        snapshot = await runtime.inbox.snapshot()
        anchor = datetime.fromisoformat(snapshot["oldest_received_at"])
        monkeypatch.setattr(runtime, "now", lambda: anchor + timedelta(hours=6))
        assert runtime.waiting_state(definition, snapshot)[0] == "waiting_batch"
        monkeypatch.setattr(runtime, "now", lambda: anchor + timedelta(hours=6, seconds=1))
        assert runtime.waiting_state(definition, snapshot)[0] is None


@pytest.mark.asyncio
async def test_triggered_backlog_survives_restart_without_waiting_again(tmp_path, monkeypatch):
    config = dream_config(max_batch_events=2)
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, _):
        await manager.append_events("dream", [event(i, [f"turn-{i}"]) for i in range(5)])
        result = await context.jobs["run_proactive_agent"](agent_name="dream")
        assert result.success and result.answer["processed"] == 2
        assert len(await (await manager.resolve("dream")).inbox.pending_ids()) == 3
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, _):
        runtime = await manager.resolve("dream")
        definition = await runtime.definition()
        snapshot = await runtime.inbox.snapshot()
        monkeypatch.setattr(runtime, "now", lambda: snapshot["receipt"].consume_ts + timedelta(seconds=1))
        assert runtime.waiting_state(definition, snapshot)[0] is None
        await manager.append_events("dream", [event(6, ["new-turn"])])
        for count in (2, 1):
            result = await context.jobs["run_proactive_agent"](agent_name="dream")
            assert result.success and result.answer["processed"] == count
        snapshot = await runtime.inbox.snapshot()
        assert snapshot["pending_ids"] == ["input-6"]
        assert runtime.waiting_state(definition, snapshot)[0] == "waiting_batch"


@pytest.mark.asyncio
async def test_each_recipient_counts_and_consumes_independently(tmp_path):
    async with running_system(tmp_path, runtimes=[dream_config(), dream_config(agent_name="other")]) as (
        manager,
        context,
        _,
    ):
        for name in ("dream", "other"):
            await manager.append_events(name, [event(1, ["same-turn"])])
        assert (await context.jobs["run_proactive_agent"](agent_name="dream")).success
        assert (await (await manager.resolve("dream")).inbox.snapshot())["pending_turns"] == 0
        assert (await (await manager.resolve("other")).inbox.snapshot())["pending_turns"] == 1


@pytest.mark.asyncio
async def test_retry_keeps_the_triggered_batch_separate_from_new_arrivals(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[dream_config(max_batch_events=2)]) as (manager, context, wrapper):
        runtime = await manager.resolve("dream")
        await manager.append_events("dream", [event(i) for i in range(3)])

        async def failed(_query, **options):
            yield reply_end(options["resume"], "failed")

        with monkeypatch.context() as patch:
            patch.setattr(wrapper, "reply_stream", failed)
            assert not (await context.jobs["run_proactive_agent"](agent_name="dream")).success
        await manager.append_events("dream", [event(4)])
        for count in (2, 1):
            response = await context.jobs["run_proactive_agent"](agent_name="dream")
            assert response.success and response.answer["processed"] == count
        assert await runtime.inbox.pending_ids() == {"input-4"}


@pytest.mark.parametrize("outcome", ["failed", "interrupted"])
@pytest.mark.asyncio
async def test_first_failed_trigger_preserves_its_selection_across_restart(tmp_path, monkeypatch, outcome):
    config = dream_config(max_batch_events=2, event_trigger={"pending_turns_threshold": 2, "max_interval_hours": 6})
    async with running_system(tmp_path, runtimes=[config]) as (manager, context, wrapper):
        await manager.append_events("dream", [event(i, [f"turn-{i}"]) for i in range(3)])

        async def fail(_query, **options):
            if outcome == "interrupted":
                raise asyncio.CancelledError
            yield reply_end(options["resume"], "failed")

        monkeypatch.setattr(wrapper, "reply_stream", fail)
        if outcome == "interrupted":
            with pytest.raises(asyncio.CancelledError):
                await context.jobs["run_proactive_agent"](agent_name="dream")
        else:
            assert not (await context.jobs["run_proactive_agent"](agent_name="dream")).success
        runtime = await manager.resolve("dream")
        assert not await runtime.inbox.receipts()
        await manager.append_events("dream", [event(4, ["later-turn"])])

    async with running_system(tmp_path, runtimes=[config]) as (manager, context, _):
        runtime = await manager.resolve("dream")
        for count in (2, 1):
            assert runtime.waiting_state(await runtime.definition(), await runtime.inbox.snapshot())[0] is None
            result = await context.jobs["run_proactive_agent"](agent_name="dream")
            assert result.success and result.answer["processed"] == count
        assert await runtime.inbox.pending_ids() == {"input-4"}
        assert runtime.waiting_state(await runtime.definition(), await runtime.inbox.snapshot())[0] == "waiting_batch"


@pytest.mark.asyncio
async def test_uncertain_selection_write_is_read_back_before_retry(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[dream_config(max_batch_events=2)]) as (manager, context, wrapper):
        runtime = await manager.resolve("dream")
        await manager.append_events("dream", [event(i) for i in range(3)])
        write = runtime.files.write_json

        def uncertain(path, value):
            write(path, value)
            if path == runtime.event_batch_path:
                raise OSError("Selection committed but confirmation failed")

        with monkeypatch.context() as patch:
            patch.setattr(runtime.files, "write_json", uncertain)
            assert not (await context.jobs["run_proactive_agent"](agent_name="dream")).success
        assert not wrapper.turns
        await manager.append_events("dream", [event(4)])
        for count in (2, 1):
            result = await context.jobs["run_proactive_agent"](agent_name="dream")
            assert result.success and result.answer["processed"] == count
        assert await runtime.inbox.pending_ids() == {"input-4"}


@pytest.mark.parametrize("value", [None, {}, {"event_ids": ["input-0", "input-0"]}])
@pytest.mark.asyncio
async def test_corrupt_selection_preserves_input_and_is_not_replaced(tmp_path, value):
    async with running_system(tmp_path, runtimes=[dream_config()]) as (manager, context, wrapper):
        runtime = await manager.resolve("dream")
        await manager.append_events("dream", [event(0)])
        runtime.files.write_json(runtime.event_batch_path, value)
        before = runtime.event_batch_path.read_bytes()
        result = await context.jobs["run_proactive_agent"](agent_name="dream")
        assert not result.success and not wrapper.turns
        assert await runtime.inbox.pending_ids() == {"input-0"}
        assert runtime.event_batch_path.read_bytes() == before
