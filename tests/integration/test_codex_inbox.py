"""Read a connector batch through the Codex transport."""

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from reme.plugins.context.schema import Page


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
    shell_args = {"cmd": f"sed -n '1,{len(progress) + 2}p' remefs://resource/codex/abc/messages.jsonl"}
    app = make_app(
        ("reme_read_inbox", {}),
        ("reme_shell", shell_args),
        ("reme_shell", {"cmd": "date +%FT%T%z"}),
        ("reme_shell", {"cmd": "cat remefs://resource/codex/abc/messages.jsonl"}),
        ("reme_shell", {"cmd": "echo reviewed > remefs://resource/other.md && cat remefs://resource/other.md"}),
        context=True,
        language=language,
        wrappers={"default": {"native_tools": True}},
    )
    (tmp_path / "AGENTS.md").write_text("EXTERNAL_PROJECT_INSTRUCTIONS")
    home = tmp_path / ".codex"
    home.mkdir(exist_ok=True)
    if language == "zh":
        (home / "AGENTS.override.md").write_text("EXTERNAL_HOME_INSTRUCTIONS")
    (home / "config.toml").write_text('developer_instructions = "EXTERNAL_DEVELOPER_INSTRUCTIONS"')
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
        agent = await app.component("context_agent", "auto_memory")
        jobs = agent.job_tools
        await agent.manage_task("update_task", task="Check this session.")
        assert (await app.call("watch_codex")).success
        result = await app.call("run_auto_memory")
        assert result.success, result.answer
        # The ordinary wrapper shares the service but keeps its own role and native tools.
        wrapper = await app.component("agent_wrapper")
        assert wrapper is not agent.agent_wrapper and wrapper.app_server is agent.agent_wrapper.app_server
        normal = await wrapper.reply("Regular session.")
        assert normal["status"] == "completed"
        ordinary = str(requests.pop()["input"])
        assert "EXTERNAL_PROJECT_INSTRUCTIONS" in ordinary
        assert "EXTERNAL_DEVELOPER_INSTRUCTIONS" in ordinary
        assert ("EXTERNAL_HOME_INSTRUCTIONS" in ordinary) == (language == "zh")
        # On Linux, Codex can label the environment with the host zone even when TZ is set.
        assert "<environment_context>" in ordinary
    assert requests[0]["model"] == "qwen4-35b-a3b"
    assert all(req["reasoning"]["effort"] == "xhigh" for req in requests)
    assert {tool["name"] for tool in requests[0]["tools"]} == {f"reme_{name}" for name in jobs}
    outputs = [
        [item["output"] for item in req["input"] if item["type"] == "function_call_output"][-1] for req in requests[1:]
    ]
    (item,) = json.loads(outputs[0])["items"]
    assert item["reme_shell"] == shell_args
    assert "reme_view_image" not in item
    transcript = (tmp_path / "workspace/resource/codex/abc/messages.jsonl").read_text(encoding="utf-8")
    assert 10000 < len(transcript.encode()) <= 32 * 1024
    assert outputs[1] == transcript
    # The native SDK represents the configured system prompt as a developer message.
    initial = requests[0]["input"]
    assert [item.get("role") for item in initial] == ["developer", "user"]
    assert initial[0]["content"][0]["text"].startswith(agent.system_prompt)
    assert initial[1]["content"] == [{"type": "input_text", "text": "Check this session."}]
    assert "EXTERNAL_" not in str(requests)
    assert "<environment_context>" not in str(requests)
    assert "<skills_instructions>" not in str(requests)
    assert datetime.fromisoformat(outputs[2].strip()).utcoffset() == timedelta(hours=-10)
    assert outputs[3] == transcript
    assert outputs[4] == "reviewed\n"
    assert (tmp_path / "workspace/resource/other.md").read_text(encoding="utf-8") == outputs[4]
    request = json.dumps(requests[0], ensure_ascii=False)
    assert "set -C" in request and "reme.tee(" in request
    assert "expected_generation" not in request and "reme health_check" not in request


@pytest.mark.usefixtures("review_plugin")
async def test_codex_receives_every_message_from_a_large_plugin_page(codex):
    make_app, requests = codex
    items = [{"title": f"article-{i:02d}", "text": "数据" * 900} for i in range(20)]
    components = {
        "context_agent": {
            "review": {"backend": "review", "agent_wrapper": "default", "job_tools": ["read_inbox", "shell"]}
        },
    }
    # Each call to the wrapper gets one tool invocation and a separate final response.
    app = make_app(*[("reme_read_inbox", {}), None] * 4, context=True, components=components, plugins=["test-review"])
    async with asyncio.timeout(60), app:
        agent = await app.component("context_agent", "review")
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
