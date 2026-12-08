"""Round telemetry counts unique native calls and preserves execution outcomes."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

from datetime import timedelta

import pytest

from reme.schema import StreamChunk
from reme.steps.proactive.agent import ProactiveAgentStep
from reme.utils.counter import global_counter_get
from .proactive_helpers import running_system, queue_event
from .test_proactive_agent import prepare_round, install_round, SKIP


@pytest.mark.parametrize("status", ["completed", "failed"])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "web_name,local_name",
    [("webSearch", "commandExecution"), ("WebSearch", "Grep"), ("mcp__test__WebSearch", "mcp__test__Grep")],
)
@pytest.mark.asyncio
async def test_round_statistics_and_counters_reflect_model_and_commit_outcomes(
    tmp_path,
    monkeypatch,
    status,
    native,
    web_name,
    local_name,
):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (
        manager,
        context,
        wrapper,
    ):
        runtime, record = await prepare_round(manager, context, monkeypatch)
        await queue_event(manager)
        install_round(wrapper, runtime, record, monkeypatch, text=SKIP, status=status)
        original = wrapper.reply_stream

        async def stream(query, **options):
            for event in ("start", "delta", "end"):
                yield StreamChunk(
                    chunk_type="tool_call",
                    turn_id="turn-1",
                    tool_call_id="lookup",
                    tool_call_name=web_name,
                    event=event,
                )
            for tokens in (10, 15):
                yield StreamChunk(chunk_type="usage", chunk={"input_tokens": tokens, "output_tokens": 7})
            async for chunk in original(query, **options):
                yield chunk

        if native:

            async def tool_calls(_session_id, turn_id):
                assert turn_id == "turn-1"
                return [
                    {"id": "lookup", "name": web_name},
                    {"id": "local", "name": local_name, "arguments": {"cmd": "rg facts daily"}},
                ]

            monkeypatch.setattr(wrapper, "get_tool_calls", tool_calls)
        monkeypatch.setattr(wrapper, "reply_stream", stream)
        response = await context.jobs["run_proactive_agent"](agent_name="monitor")
        stats = response.metadata["reme.agent_run"]
        assert (
            response.success == (status == "completed")
            and stats["result"] == status
            and stats["model_status"] == status
        )
        assert stats["tool_calls"] == (2 if native else 1) and stats["web_lookup_calls"] == 1
        assert stats["local_search_calls"] == int(native)
        assert stats.get("tool_call_source") == ("native" if native else None)
        assert stats["usage"] == {
            "input_tokens": 15,
            "output_tokens": 7,
            "total_tokens": 22,
        }
        assert global_counter_get(context.metadata, ["agent_runs", "event", "runs"]) == 1
        assert global_counter_get(context.metadata, ["agent_runs", "event", status]) == 1
        assert global_counter_get(context.metadata, ["agent_runs", "event", "total_tokens"]) == 22


@pytest.mark.parametrize(
    "call,expected",
    [
        ({"name": "rg"}, "local_search_calls"),
        ({"name": "grep"}, "local_search_calls"),
        ({"name": "Grep"}, "local_search_calls"),
        ({"name": "mcp__test__Grep"}, "local_search_calls"),
        ({"name": "file_search"}, "local_search_calls"),
        ({"name": "webSearch"}, "web_lookup_calls"),
        ({"name": "WebSearch"}, "web_lookup_calls"),
        ({"name": "mcp__test__WebSearch"}, "web_lookup_calls"),
        ({"name": "web_search"}, "web_lookup_calls"),
        ({"name": "mcp__reme__web_extract"}, "web_lookup_calls"),
        ({"actions": [{"type": "search"}]}, "local_search_calls"),
        ({"name": "Read", "arguments": {"file_path": "daily/result.md"}}, None),
        ({"name": "Glob", "arguments": {"pattern": "daily/*.md"}}, None),
        ({"name": "mcp__test__Read"}, None),
        ({"name": "Bash", "arguments": {"command": "rg facts daily"}}, "local_search_calls"),
        ({"name": "exec_command", "arguments": '{"cmd":"grep facts daily/*.md"}'}, "local_search_calls"),
        (
            {"name": "commandExecution", "arguments": {"cmd": "ls daily; /usr/bin/grep facts daily/*.md"}},
            "local_search_calls",
        ),
        ({"name": "Bash", "arguments": {"command": "rg --files daily"}}, None),
        ({"name": "Bash", "arguments": {"command": "echo 'rg facts daily'"}}, None),
        ({"name": "Bash", "arguments": {"command": "rg --files daily | grep facts"}}, "local_search_calls"),
        ({"name": "Bash", "arguments": {"command": "rg 'unterminated"}}, None),
        ({"name": "Bash", "arguments": "not json"}, None),
    ],
)
def test_search_classification_preserves_content_search_semantics(call, expected):
    assert ProactiveAgentStep._lookup_type(call) == expected


@pytest.mark.asyncio
async def test_exponential_backoff_is_capped_and_success_resets(tmp_path, monkeypatch):
    async with running_system(tmp_path, runtimes=[{"agent_type": "event", "agent_name": "monitor"}]) as (manager, _, _):
        runtime = await manager.resolve("monitor")
        now = runtime.now()
        monkeypatch.setattr(runtime, "now", lambda: now)
        for seconds in [5, 10, 20, 40, 80, 160, 300, 300]:
            runtime.failed_round(OSError("Unavailable"))
            assert runtime.retry_at == now + timedelta(seconds=seconds)
        runtime.completed_round()
        assert runtime.retry_delay == 0 and runtime.retry_at is None and runtime.error is None
