"""Read a connector batch through the Codex transport."""

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from reme.components.connector import Page


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "zh"])
async def test_codex_reads_current_context_batch(tmp_path, codex, language):
    make_app, requests = codex
    # A single Inbox range can exceed Codex's default tool output budget.
    progress = [
        {
            "type": "response_item",
            "payload": {
                "id": str(i),
                "type": "message",
                "role": "assistant",
                "phase": "commentary",
                "turn_id": "a",
                "content": [{"type": "output_text", "text": f"Part {i} " + "进展" * 440}],
            },
        }
        for i in range(8)
    ]
    shell_args = {"cmd": f"sed -n '1,{len(progress) + 2}p' remefs://resource/codex/abc.jsonl"}
    app = make_app(
        "default",
        ("reme_read_inbox", {}),
        ("reme_shell", shell_args),
        ("reme_shell", {"cmd": "date +%FT%T%z"}),
        ("reme_shell", {"cmd": "cat remefs://resource/codex/abc.jsonl"}),
        ("reme_shell", {"cmd": "echo bad > remefs://resource/other.md"}),
        language=language,
        wrappers={"default": {"native_tools": True}},
    )
    app.config.timezone = "Pacific/Honolulu"
    source = tmp_path / "sessions" / "2026/01/02/rollout-abc.jsonl"
    source.parent.mkdir(parents=True)
    events = [
        {"type": "session_meta", "payload": {"id": "abc"}},
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "a", "message": "loopback question"}},
        *progress,
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "a", "last_agent_message": "done"}},
    ]
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    async with asyncio.timeout(60), app:
        jobs = app.context.components["context_agent"]["auto_memory"].job_tools
        assert (await app.run_job("watch_codex")).success
        result = await app.run_job("run_auto_memory")
        assert result.success, result.answer
    assert requests[0]["model"] == "qwen4-35b-a3b"
    assert all(req["reasoning"]["effort"] == "xhigh" for req in requests)
    assert {tool["name"] for tool in requests[0]["tools"]} == {f"reme_{name}" for name in jobs}
    outputs = [
        [item["output"] for item in req["input"] if item["type"] == "function_call_output"][-1] for req in requests[1:]
    ]
    (item,) = json.loads(outputs[0])["items"]
    assert item["reme_shell"] == shell_args
    assert "reme_view_image" not in item
    transcript = (tmp_path / "workspace/resource/codex/abc.jsonl").read_text(encoding="utf-8")
    assert 10000 < len(transcript.encode()) <= 32 * 1024
    assert outputs[1] == transcript
    assert "<timezone>Pacific/Honolulu</timezone>" in str(requests[0]["input"])
    assert datetime.fromisoformat(outputs[2].strip()).utcoffset() == timedelta(hours=-10)
    assert "not authorized" in str(outputs[3]) and "not authorized" in str(outputs[4])
    assert not (tmp_path / "workspace/resource/other.md").exists()
    request = json.dumps(requests[0], ensure_ascii=False)
    assert "tee --create-only" in request and "reme.tee(" in request
    assert "expected_generation" not in request and "reme health_check" not in request


@pytest.mark.asyncio
@pytest.mark.usefixtures("review_plugin")
async def test_codex_receives_every_message_from_a_large_plugin_page(codex):
    make_app, requests = codex
    items = [{"title": f"article-{i:02d}", "text": "数据" * 900} for i in range(20)]
    components = {
        "inbox": {"review": {"backend": "message"}},
        "context_agent": {
            "review": {"backend": "review", "agent_wrapper": "default", "job_tools": ["read_inbox", "shell"]}
        },
    }
    # Each call to the wrapper gets one tool invocation and a separate final response.
    app = make_app("default", *[("reme_read_inbox", {}), None] * 4, components=components, plugins=["test-review"])
    async with asyncio.timeout(60), app:
        agent = app.context.components["context_agent"]["review"]
        page = Page(items=items, next_cursor={"id": 1})
        feed = SimpleNamespace(name="test", fetch=AsyncMock(return_value=page))
        assert await agent.inbox.collect(feed) == 20
        assert await agent.run() == "completed"
        assert not await agent.inbox.has_pending()
    batches = [
        json.loads(item["output"])["items"]
        for req in requests
        for item in req["input"]
        if item["type"] == "function_call_output"
    ]
    assert list(map(len, batches)) == [5, 5, 5, 5]
    assert [item for batch in batches for item in batch] == items
