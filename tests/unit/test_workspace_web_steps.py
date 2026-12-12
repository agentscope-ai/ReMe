"""Focused contracts used by the local ReMe workspace web client."""

import asyncio

import pytest

from reme.components.agent.agent_wrapper import CodexAgentWrapper
from reme.core.context import ApplicationContext, RuntimeContext
from reme.enumeration import ChunkEnum
from reme.schema import StreamChunk
from reme.steps.common.chat import ChatStep


class _StreamingAgent(CodexAgentWrapper):
    """Minimal agent that records resume/tool arguments and emits rich chunks."""

    def __init__(self, **kwargs):
        super().__init__(app_server="", **kwargs)
        self.reply_kwargs = {}

    async def reply(self, inputs, **kwargs) -> dict:
        raise AssertionError("ChatStep must always use reply_stream()")

    async def reply_stream(self, inputs, **kwargs):
        self.reply_kwargs = kwargs
        yield StreamChunk(chunk_type=ChunkEnum.TOOL_CALL, chunk="{}", tool_call_id="tool-1", tool_call_name="search")
        yield StreamChunk(chunk_type=ChunkEnum.CONTENT, chunk="hello", session_id="session-new")
        yield StreamChunk(
            chunk_type=ChunkEnum.REPLY_END,
            event="end",
            status="completed",
            session_id="session-new",
            chunk={
                key: value
                for key, value in self._reply_result(session_id="session-new", result="hello", raw={}).items()
                if key != "events"
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True])
async def test_chat_step_streams_rich_chunks_and_resumes_session(tmp_path, resume):
    """Only a new session receives the configured tool declaration."""

    app_context = ApplicationContext(workspace_dir=str(tmp_path), timezone="Asia/Shanghai")
    agent = _StreamingAgent(app_context=app_context)
    queue = asyncio.Queue()
    context = RuntimeContext(stream_queue=queue, query="hello", **({"session_id": "session-old"} if resume else {}))

    response = await ChatStep(agent_wrapper=agent, app_context=app_context, job_tools=["search", "reme_read"])(context)

    chunks = [await queue.get(), await queue.get(), await queue.get()]
    assert response.answer == "hello"
    assert chunks[0].tool_call_name == "search"
    assert chunks[1].session_id == "session-new"
    assert chunks[2].chunk["result"] == "hello"
    if resume:
        assert agent.reply_kwargs == {"resume": "session-old"}
    else:
        assert agent.reply_kwargs == {"job_tools": ["search", "reme_read"], "native_tools": True}
