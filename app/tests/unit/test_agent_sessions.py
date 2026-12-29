import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from reme_app import Application
from reme_app.components.agent_wrapper.codex import CodexAgentWrapper
from reme_app.schema.agent import TokenUsage


async def test_codex_service_is_shared_only_within_one_application(tmp_path):
    components = {"agent_wrapper": {name: {"backend": "codex"} for name in ("first", "second")}}
    config = {"workspace": {"root": str(tmp_path)}, "components": components}
    async with Application(**config) as host:
        first = await host.component("agent_wrapper", "first")
        second = await host.component("agent_wrapper", "second")
        server = await host.component("codex_app_server")
        assert first.app_server is second.app_server is server
        assert server.session_path == tmp_path / "agents" / ".codex"
        async with Application(runtime_plan=host.runtime_plan, lazy_components=True) as other:
            wrapper = await other.component("agent_wrapper", "first")
            assert wrapper.app_server is await other.component("codex_app_server")
            assert wrapper.app_server is not server
        assert not wrapper.app_server.is_started
        assert server.is_started


async def test_standalone_codex_wrapper_leaves_supplied_server_running():
    from reme_app.components.codex_app_server.sdk import SdkCodexAppServer

    settings = CodexAgentWrapper.settings_model(model="example", job_tools=["version"])
    async with SdkCodexAppServer() as server:
        async with CodexAgentWrapper(
            name="assistant", backend="codex", settings=settings, refs={"app_server": server}
        ) as wrapper:
            assert (wrapper.name, wrapper.backend) == ("assistant", "codex")
            assert wrapper.settings.model == "example"
            assert wrapper.job_tools == ("version",)
            assert wrapper.app_server is server
        assert server.is_started


def test_codex_rollout_only_defers_an_unfinished_tail(tmp_path):
    from reme_app.components.codex_app_server.rollout_records import (
        RolloutRecordError,
        read_records,
    )
    from reme_app.components.codex_app_server.tool_config import (
        saved_dynamic_tools,
    )

    path = tmp_path / "rollout.jsonl"
    header = {"type": "session_meta", "payload": {"name": "中文"}}
    complete = b"\n\0" + json.dumps(header, ensure_ascii=False).encode("utf-8") + b"\n"
    path.write_bytes(complete + b'{"incomplete"')
    assert list(read_records(path, "session")) == [header]

    path.write_bytes(complete + b'{"incomplete"\n')
    assert saved_dynamic_tools(path, "session") == []
    with pytest.raises(RolloutRecordError, match=f"line=3 offset={len(complete)}"):
        list(read_records(path, "session"))


async def test_codex_context_server_closes_on_every_restart(tmp_path):
    from reme_app.components.codex_app_server.sdk import (
        SdkCodexAppServer,
    )

    (tmp_path / "AGENTS.md").touch()
    server = SdkCodexAppServer(settings={"codex_home": tmp_path})
    for _ in range(2):
        async with server:
            child = server.for_context()
            assert child is not server and child is server.for_context()
            await child.start()
        assert not child.is_started


async def test_codex_usage_uses_the_verified_session_path(tmp_path, monkeypatch):
    from reme_app.components.codex_app_server.sdk import (
        SdkCodexAppServer,
        _ThreadState,
    )

    home = tmp_path / "home"
    home.mkdir()
    path = home / "rollout.jsonl"
    usage = {"input_tokens": 7, "output_tokens": 3}
    payload = {"type": "token_count", "info": {"total_token_usage": usage}}
    path.write_text(json.dumps({"type": "event_msg", "payload": payload}), encoding="utf-8")

    async with SdkCodexAppServer(settings={"codex_home": home}) as server:
        client = AsyncMock()
        monkeypatch.setattr(server, "_get_client", client)
        read = client.return_value._client.thread_read
        server._threads["session"] = _ThreadState()
        read.return_value.thread.path = str(tmp_path / "outside.jsonl")
        with pytest.raises(ValueError, match="outside"):
            await server.token_usage("session")

        read.return_value.thread.path = str(path)
        assert await server.token_usage("session") == TokenUsage(**usage)
        server._threads["temporary"] = _ThreadState(ephemeral=True)
        assert await server.token_usage("temporary") == TokenUsage()
        assert read.await_count == 2


def test_token_usage_uses_only_native_input_and_output_counters():
    from agentscope.message import Usage

    native = Usage(input_tokens=7, output_tokens=3, cache_input_tokens=2)
    usage = TokenUsage.from_provider(native)
    assert usage.model_dump() == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    assert TokenUsage.from_provider({"prompt_tokens": 7, "completion_tokens": 3}) == TokenUsage()


def test_token_usage_total_tracks_current_counters():
    usage = TokenUsage.from_provider({"output_tokens": 3, "total_tokens": 10})
    assert usage.total_tokens == 3
    usage.input_tokens = 5
    assert usage.total_tokens == usage.model_dump()["total_tokens"] == 8


async def test_agentscope_native_state_has_a_separate_size_budget(tmp_path):
    from agentscope.message import UserMsg
    from agentscope.permission import PermissionMode
    from reme_app.components.agent_wrapper.agentscope.session_store import (
        AsSessionStore,
    )
    from reme_app.utils.workspace_files import (
        DEFAULT_MAX_FILE_BYTES,
        WorkspaceFiles,
    )

    store = AsSessionStore(tmp_path)
    session_id = str(uuid4())
    text = "x" * DEFAULT_MAX_FILE_BYTES
    async with store.open({"session_id": session_id}, PermissionMode.BYPASS) as state:
        state.context.append(UserMsg(name="user", content=text))
        await store.save(state)
    path = store.path(session_id)
    assert path.stat().st_size > DEFAULT_MAX_FILE_BYTES
    with pytest.raises(ValueError, match="bytes"):
        WorkspaceFiles(tmp_path).read(path)
    async with store.open({"resume": session_id}, PermissionMode.BYPASS) as restored:
        assert restored.context[0].get_text_content() == text


@pytest.mark.parametrize("field", ["context", "unknown"])
async def test_agentscope_rejects_incomplete_or_unrecognized_state(tmp_path, field):
    from agentscope.permission import PermissionMode
    from reme_app.components.agent_wrapper.agentscope.session_store import (
        AsSessionStore,
    )

    store = AsSessionStore(tmp_path)
    session_id = str(uuid4())
    async with store.open({"session_id": session_id}, PermissionMode.BYPASS) as state:
        await store.save(state)
    path = store.path(session_id)
    data = json.loads(path.read_text())
    if field == "context":
        del data[field]
    else:
        data[field] = []
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid AgentScope session fields"):
        async with store.open({"resume": session_id}, PermissionMode.BYPASS):
            pytest.fail("Invalid session opened")
    assert json.loads(path.read_text()) == data
