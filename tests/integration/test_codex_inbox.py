"""Verify that tool calls coming from the native transport can access only their own batch."""

import asyncio
import json

import pytest

from reme import Application
from reme.config import resolve_app_config


@pytest.mark.asyncio
async def test_codex_reads_current_context_batch(tmp_path, local_responses, tool_calls):
    url, requests = local_responses
    tool_calls[1] = ("reme_read_inbox", {})
    tool_calls[2] = ("reme_shell", {"cmd": "sed -n '1,2p' remefs://resource/codex/abc.jsonl"})
    source = tmp_path / "sessions" / "2026/01/02/rollout-abc.jsonl"
    source.parent.mkdir(parents=True)
    events = [
        {"type": "session_meta", "payload": {"id": "abc"}},
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "a", "message": "loopback question"}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "a", "last_agent_message": "done"}},
    ]
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    config = resolve_app_config(workspace_dir=str(tmp_path / "out"), log_config=False, log_to_file=False)
    groups = config["components"]
    groups["connector"]["local_codex"].update(root=str(tmp_path / "sessions"), start_at="beginning")
    groups["connector"]["local_claude"]["root"] = str(tmp_path / "claude")
    groups["codex_app_server"] = {
        "default": {"backend": "sdk", "api_key": "local-stub", "base_url": url, "codex_home": str(tmp_path / ".codex")}
    }
    groups["agent_wrapper"]["default"] = {"backend": "codex", "model": "gpt-5.2", "cwd": str(tmp_path)}
    app = Application(**config)
    app.context.schedule_cron = False
    async with asyncio.timeout(60), app:
        assert (await app.run_job("watch_codex")).success
        result = await app.run_job("run_auto_memory")
        assert result.success, result.answer
    outputs = [
        [item["output"] for item in req["input"] if item["type"] == "function_call_output"][-1] for req in requests[1:]
    ]
    assert "reme_shell.cmd" in str(outputs[0]), outputs
    assert "loopback question" in str(outputs[1]), outputs
