"""Read a connector batch through the Codex transport."""

import asyncio
import json
from datetime import datetime, timedelta

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "zh"])
async def test_codex_reads_current_context_batch(tmp_path, codex, language):
    make_app, requests = codex
    shell_args = {"cmd": "sed -n '1,2p' remefs://resource/codex/abc.jsonl"}
    app = make_app(
        "default",
        ("reme_read_inbox", {}),
        ("reme_shell", shell_args),
        ("reme_shell", {"cmd": "date +%FT%T%z"}),
        ("reme_shell", {"cmd": "cat remefs://resource/codex/abc.jsonl"}),
        ("reme_shell", {"cmd": "echo bad > remefs://resource/other.md"}),
        language=language,
    )
    app.config.timezone = "Pacific/Honolulu"
    source = tmp_path / "sessions" / "2026/01/02/rollout-abc.jsonl"
    source.parent.mkdir(parents=True)
    events = [
        {"type": "session_meta", "payload": {"id": "abc"}},
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "a", "message": "loopback question"}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "a", "last_agent_message": "done"}},
    ]
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    async with asyncio.timeout(60), app:
        assert (await app.run_job("watch_codex")).success
        result = await app.run_job("run_auto_memory")
        assert result.success, result.answer
    outputs = [
        [item["output"] for item in req["input"] if item["type"] == "function_call_output"][-1] for req in requests[1:]
    ]
    (item,) = json.loads(outputs[0])["items"]
    assert item["reme_shell"] == shell_args
    assert "reme_view_image" not in item
    assert "loopback question" in str(outputs[1]), outputs
    assert "<timezone>Pacific/Honolulu</timezone>" in str(requests[0]["input"])
    assert datetime.fromisoformat(outputs[2].strip()).utcoffset() == timedelta(hours=-10)
    assert "not authorized" in str(outputs[3]) and "not authorized" in str(outputs[4])
    assert not (tmp_path / "workspace/resource/other.md").exists()
    request = json.dumps(requests[0], ensure_ascii=False)
    shell, python = (
        ("Shell 只读", "只读的 WASI Python") if language == "zh" else ("Read-only Shell", "read-only WASI Python")
    )
    assert shell in request and python in request
    assert "expected_generation" not in request and "reme health_check" not in request
