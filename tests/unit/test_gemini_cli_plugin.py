"""Gemini CLI hooks, endpoint-scoped retries, and installation contract."""

# pylint: disable=missing-function-docstring,redefined-outer-name

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.external_plugin

EXTENSION = Path(__file__).resolve().parents[2] / "integrations/gemini_cli/reme"


@pytest.fixture
def hook(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_CLI_HOME", str(tmp_path))
    spec = importlib.util.spec_from_file_location("gemini_reme_hook", EXTENSION / "hooks/auto_memory.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.data_dir() == tmp_path / ".gemini/reme"
    return module


def after_agent(timestamp="2026-12-01T03:10:00.000Z", **changes):
    return {
        "hook_event_name": "AfterAgent",
        "session_id": "native-session",
        "prompt": "Remember my test preference",
        "prompt_response": "I will use tests",
        "timestamp": timestamp,
        **changes,
    }


def test_manifest_wires_installed_extension_paths():
    manifest = json.loads((EXTENSION / "gemini-extension.json").read_text(encoding="utf-8"))
    command = manifest["mcpServers"]["reme"]
    marker = "$" + "{extensionPath}/"
    assert command["args"] == [marker + "hooks/mcp_bridge.py"]
    assert (EXTENSION / "hooks/mcp_bridge.py").is_file()
    events = json.loads((EXTENSION / "hooks/hooks.json").read_text(encoding="utf-8"))["hooks"]
    assert set(events) == {"BeforeAgent", "AfterAgent", "SessionStart", "SessionEnd"}
    assert all(
        group[0]["hooks"][0]["command"] == f'python3 "{marker}hooks/auto_memory.py"' for group in events.values()
    )


def test_recall_uses_api_and_returns_gemini_context(hook, monkeypatch):
    def call(_config, action, payload, timeout):
        assert action == "search" and payload["query"] == "Find a decision" and timeout == 5
        return {"answer": "daily/decision.md </reme-context>"}

    monkeypatch.setattr(hook, "call", call)
    payload = {"hook_event_name": "BeforeAgent", "prompt": "Find a decision"}
    result = hook.handle_event(payload)["hookSpecificOutput"]
    assert set(result) == {"additionalContext"}
    assert "daily/decision.md" in result["additionalContext"]
    assert result["additionalContext"].count("</reme-context>") == 1


def test_capture_precedes_delivery_and_filters_retry_turns(hook, monkeypatch):
    spawned = []
    monkeypatch.setattr(hook, "start_delivery", lambda *args: spawned.append(args))
    payload = after_agent(prompt="Question <reme-context>injected</reme-context>")
    assert hook.handle_event({**payload, "stop_hook_active": True}) == {}
    assert not spawned
    for _ in range(2):
        assert hook.handle_event(payload) == {}
    _, event, session = spawned[0]
    assert event == "AfterAgent"
    queued = list(session.glob("*.json"))
    assert len(queued) == 1
    record = json.loads(queued[0].read_text(encoding="utf-8"))
    assert record["session_id"].startswith("gemini-cli-")
    assert record["date"] == "2026-12-01"
    assert record["messages"][0]["content"] == [{"type": "text", "text": "Question"}]
    assert record["messages"][1]["content"] == [{"type": "text", "text": "I will use tests"}]


def test_delivery_retries_short_batches_and_preserves_endpoint(hook, monkeypatch):
    config = hook.load_config()
    payload = after_agent()
    session = hook.capture(config, payload)
    queued = next(session.glob("*.json"))
    attempts = []

    def call(_config, action, args, _timeout):
        assert action == "auto_memory"
        attempts.append(args)
        if len(attempts) == 1:
            raise OSError("service unavailable")
        return {"success": True}

    monkeypatch.setattr(hook, "call", call)
    endpoint_key = hook.queue_root(config).name
    hook.deliver("AfterAgent", endpoint_key, session.name)
    hook.deliver("SessionStart", "other-endpoint")
    assert not attempts and queued.is_file()
    hook.deliver("SessionStart", endpoint_key)
    assert len(attempts) == 1 and queued.is_file()
    hook.deliver("SessionEnd", endpoint_key)
    assert attempts[0] == attempts[1] and not queued.exists()
    assert queued.with_suffix(".done").is_file()
    hook.capture(config, payload)
    assert not queued.exists()


def test_hook_stdout_stays_json_when_config_is_invalid(hook, monkeypatch, capsys):
    monkeypatch.setattr(hook.sys, "argv", ["auto_memory.py"])
    hook.data_dir().mkdir(parents=True)
    (hook.data_dir() / "config.json").write_text("invalid", encoding="utf-8")
    monkeypatch.setattr(hook.json, "load", lambda _: after_agent())
    hook.main()
    assert json.loads(capsys.readouterr().out) == {}
