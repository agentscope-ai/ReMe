"""Check wrapper timestamps without contacting a model provider."""

import os
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from agentscope.message import TextBlock
from agentscope.model import ChatResponse
from native_cases import bind_component, invoke
from reme_app.components.agent_wrapper.claude_code import CcAgentWrapper
from reme_app.components.agent_wrapper.codex import CodexAgentWrapper
from reme_app.components.codex_app_server.sdk import SdkCodexAppServer
from reme_app.utils import timezone as zones


def check_instructions(prompt):
    assert "Current time:" not in prompt and "当前时间：" not in prompt
    assert "Time zone:" not in prompt and "当前时区：" not in prompt
    assert '{"cmd":"date +%FT%T%z"}' not in prompt


@pytest.mark.parametrize("language", ["en", "zh"])
async def test_agentscope_uses_one_local_time_hint_on_reply_and_resume(make_app, language):
    model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
    model.return_value = ChatResponse(content=[TextBlock(text="ok")], is_last=True)
    async with make_app(
        "default_as",
        timezone="Asia/Shanghai",
        language=language,
        components={"agent_wrapper": {"default": {"settings": {"job_tools": []}}}},
    ) as app:
        wrapper = await app.component("agent_wrapper")
        wrapper.as_llm.model = model
        first = await wrapper.reply("hello")
        assert first["status"] == "completed", first["error"]
        second = await wrapper.reply("again", resume=first["session_id"])
        assert second["status"] == "completed", second["error"]

    assert model.await_count == 2
    for call in model.await_args_list:
        system, *messages = call.kwargs["messages"]
        check_instructions(system.content[0].text)
        text = "".join(msg.model_dump_json() for msg in messages)
        assert text.count("<current-time>") == 1
        assert text.count("<timezone>Asia/Shanghai</timezone>") == 1


@pytest.mark.parametrize("language", ["en", "zh"])
def test_native_sdks_use_app_timezone_without_changing_parent(make_app, monkeypatch, language):
    monkeypatch.setenv("TZ", "UTC")
    environment = {"TZ": "Asia/Shanghai", "EXAMPLE": "preserved"}
    context = make_app(timezone="Pacific/Honolulu", language=language, environment=environment)
    codex = bind_component(context, CodexAgentWrapper())
    server = bind_component(context, SdkCodexAppServer())
    claude = bind_component(context, CcAgentWrapper())
    with claude._invocation({}) as settings:
        options = claude._build_options(env={"TZ": "Europe/London"}, **settings)
    with codex._invocation({}) as settings:
        check_instructions(codex._thread_options(settings)["base_instructions"])
    check_instructions(options.system_prompt["prompt"])
    for env in (server._client_config().env, options.env):
        assert env["TZ"] == "Pacific/Honolulu"
        assert env["EXAMPLE"] == "preserved"
    assert context.config.environment == environment
    assert os.environ["TZ"] == "UTC"


@pytest.mark.parametrize("zone, minutes", [("Asia/Kathmandu", 345), (None, 0)])
async def test_date_matches_agent_timezone_and_utc_override(make_app, monkeypatch, zone, minutes):
    monkeypatch.setenv("TZ", "UTC")
    async with make_app("default", timezone=zone) as app:
        wrapper = await app.component("agent_wrapper")
        assert wrapper.subprocess_environment["TZ"] == (zone or "UTC")
        for command, offset in (("date +%FT%T%z", minutes), ("date -u +%FT%TZ", 0)):
            before = int(time.time())
            result = await invoke(app, "shell", cmd=command)
            assert result.success, result.answer
            stamp = datetime.fromisoformat(result.answer.strip())
            assert stamp.utcoffset() == timedelta(minutes=offset)
            assert before <= stamp.timestamp() <= time.time()


@pytest.mark.parametrize("zone", ["", "Bad/TimeZone", "../localtime"])
def test_invalid_timezone_fails_during_configuration(make_app, zone):
    with pytest.raises(ValueError, match="IANA timezone"):
        make_app(timezone=zone)


async def test_explicit_null_uses_host_rules_when_zone_name_is_missing(make_app, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr("tzlocal.get_localzone_name", lambda: None)
    monkeypatch.setattr(zones, "system_timezone", lambda: timezone.utc)
    assert make_app().config.timezone == "Asia/Shanghai"
    async with make_app("default", timezone=None) as app:
        wrapper = await app.component("agent_wrapper")
        assert wrapper.subprocess_environment["TZ"] == "UTC"
        assert (await invoke(app, "shell", cmd="date +%z")).answer.strip() == "+0000"


def test_agents_require_a_name_for_unidentified_regional_time(make_app, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr(zones, "system_timezone", lambda: timezone(timedelta(hours=3)))
    context = make_app(timezone=None)
    with pytest.raises(ValueError, match="IANA name"):
        bind_component(context, SdkCodexAppServer())._client_config()
