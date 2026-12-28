"""Codex completion and the final ReMe outcome can differ after output parsing."""

import asyncio

import pytest

from reme.plugins.context_agent.schema.agent_reply import collect_reply, replay_reply


@pytest.mark.parametrize(("schema", "status"), [(None, "completed"), ({"type": "object"}, "failed")])
async def test_codex_reply_end_uses_final_status(codex, schema, status):
    make_app, _ = codex
    async with asyncio.timeout(60), make_app("file_system") as app:
        wrapper = await app.component("agent_wrapper")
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

    assert await collect_reply(replay_reply(reply)) == reply


async def test_codex_usage_counts_each_turn_once(codex):
    make_app, _ = codex
    app = make_app("file_system", ("reme_version", {}), wrappers={"default": {"job_tools": ["version"]}})
    async with asyncio.timeout(60), app:
        wrapper = await app.component("agent_wrapper")
        first = await wrapper.reply("Get the version.")
        second = await wrapper.reply("Say done.", resume=first["session_id"])

        for reply, totals in ((first, [10, 20]), (second, [10])):
            snapshots = [event["chunk"] for event in reply["events"] if event["chunk_type"] == "usage"]
            assert [snapshot["total_tokens"] for snapshot in snapshots] == totals
            assert reply["usage"] == snapshots[-1]
        assert second["raw"]["usage"]["total"]["totalTokens"] == 30
        assert app.metadata["agent.usage"][wrapper.name]["total_tokens"] == 30
