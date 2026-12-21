"""Session calls cannot redefine an agent's prompt or tools."""

from unittest.mock import AsyncMock

import pytest
from agentscope.message import TextBlock
from agentscope.model import ChatResponse

from reme.components.agent.agent_wrapper import CcAgentWrapper, CodexAgentWrapper
from reme.core.job_scope import service_tool_scope


@pytest.mark.asyncio
async def test_session_calls_reject_prompt_and_tool_overrides(make_app):
    async with make_app("default") as app:
        agents = (
            app.context.components["agent_wrapper"]["default"],
            CcAgentWrapper(app_context=app.context),
            CodexAgentWrapper(app_context=app.context),
        )
        for agent in agents:
            for key in (
                "base_system_prompt",
                "system_prompt",
                "skills",
                "base_instructions",
                "job_tools",
                "native_tools",
                "mcp_servers",
                "tools",
                "config",
            ):
                with pytest.raises(TypeError, match=key):
                    await agent.reply("test", resume="existing", **{key: None})
                with pytest.raises(TypeError, match=key):
                    await agent.create_session(resume="existing", fork_session=True, **{key: None})
            with pytest.raises(TypeError, match="job_tools"):
                await agent.reply("test", job_tools=[])


@pytest.mark.asyncio
async def test_agentscope_resume_uses_current_wrapper_settings(make_app):
    def configured(prompt, job):
        wrapper = {"base_system_prompt": prompt, "job_tools": [job]}
        return make_app("default", components={"agent_wrapper": {"default": wrapper}})

    async with configured("Initial prompt", "version") as app:
        session = await app.context.components["agent_wrapper"]["default"].create_session()

    async with configured("Updated prompt", "help") as app:
        agent = app.context.components["agent_wrapper"]["default"]
        model = AsyncMock(model="test", context_size=200000, count_tokens=AsyncMock(return_value=100))
        model.return_value = ChatResponse(content=[TextBlock(text="ok")], is_last=True)
        agent.as_llm.model = model
        reply = await agent.reply("hello", resume=session)
        assert reply["status"] == "completed"
        request = model.await_args.kwargs
        assert "Updated prompt" in request["messages"][0].content[0].text
        assert [tool["function"]["name"] for tool in request["tools"]] == ["reme_help"]


@pytest.mark.asyncio
async def test_codex_resume_keeps_native_instructions_and_rechecks_access(make_app):
    async with make_app("default") as app:
        agent = CodexAgentWrapper(app_context=app.context, base_system_prompt="Reader", job_tools=["shell"])
        for key in ("resume", "session_id"):
            options = await agent._session_options({key: "existing"})
            thread = agent._thread_options(options)
            assert "base_instructions" not in thread and "developer_instructions" not in thread
            assert [job.name for job in agent._bound_tools(options)] == ["shell"]
            with service_tool_scope([]), pytest.raises(ValueError, match="unavailable"):
                agent._bound_tools(options)


@pytest.mark.parametrize("option", ["system_prompt", "base_instructions", "skills"])
def test_removed_wrapper_options_are_rejected(make_app, option):
    for cls in (CcAgentWrapper, CodexAgentWrapper):
        with pytest.raises(TypeError, match=option):
            cls(app_context=make_app().context, **{option: "test"})
