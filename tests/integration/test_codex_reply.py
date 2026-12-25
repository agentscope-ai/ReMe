"""Codex completion and the final ReMe outcome can differ after output parsing."""

import asyncio

import pytest

from reme.core.context import RuntimeContext
from reme.schema import collect_reply, replay_reply


@pytest.mark.asyncio
@pytest.mark.parametrize(("schema", "status"), [(None, "completed"), ({"type": "object"}, "failed")])
async def test_codex_reply_end_uses_final_status(codex, schema, status):
    make_app, _ = codex
    async with asyncio.timeout(60), make_app("file_system", jobs=["version"]) as app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        reply = await wrapper.reply("Say done.", output_schema=schema)

    (start,) = [event for event in reply["events"] if event["chunk_type"] == "reply_start"]
    (end,) = [event for event in reply["events"] if event["chunk_type"] == "reply_end"]
    assert start["turn_id"] == end["turn_id"] == start["metadata"]["native"]["payload"]["turn"]["id"]
    assert "turn_id" not in start["metadata"] and "turn_id" not in end["metadata"]
    assert end is reply["events"][-1]
    assert all(
        (event["session_id"], event["turn_id"]) == (reply["session_id"], end["turn_id"]) for event in reply["events"]
    )
    assert end["status"] == end["chunk"]["status"] == reply["status"] == status
    assert "status" not in end["metadata"] and "error" not in end["metadata"]
    native = end["metadata"]["native"]
    assert native["method"] == "turn/completed"
    assert native["payload"]["turn"]["status"] == reply["raw"]["status"] == "completed"
    assert end["turn_id"] == native["payload"]["turn"]["id"]
    assert end["metadata"]["duration_ms"] == native["payload"]["turn"]["durationMs"]
    if schema is not None:
        assert "invalid JSON" in reply["error"]

    context = RuntimeContext(stream_queue=asyncio.Queue())
    assert await collect_reply(replay_reply(reply), context.add_stream_chunk) == reply
    assert context.stream_error == reply["error"]


@pytest.mark.asyncio
async def test_codex_usage_counts_each_turn_once(codex):
    make_app, _ = codex
    app = make_app(
        "file_system", ("reme_version", {}), jobs=["version"], wrappers={"default": {"job_tools": ["version"]}}
    )
    async with asyncio.timeout(60), app:
        wrapper = app.context.components["agent_wrapper"]["default"]
        first = await wrapper.reply("Get the version.")
        second = await wrapper.reply("Say done.", resume=first["session_id"])

        for reply, totals in ((first, [10, 20]), (second, [10])):
            snapshots = [event["chunk"] for event in reply["events"] if event["chunk_type"] == "usage"]
            assert [snapshot["total_tokens"] for snapshot in snapshots] == totals
            assert reply["usage"] == snapshots[-1]
        assert second["raw"]["usage"]["total"]["totalTokens"] == 30
        assert app.context.metadata["agent.usage"][wrapper.name]["total_tokens"] == 30
