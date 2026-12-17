"""Focused contracts used by the local ReMe workspace web client."""

import asyncio

import pytest

from reme import Application
from reme.config import resolve_app_config
from reme.components.agent.agent_wrapper import CodexAgentWrapper
from reme.core.context import ApplicationContext, RuntimeContext
from reme.enumeration import ChunkEnum
from reme.schema import StreamChunk
from reme.steps.agent.chat import ChatStep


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

    response = await ChatStep(agent_wrapper=agent, app_context=app_context, job_tools=["search", "shell"])(context)

    chunks = [await queue.get(), await queue.get(), await queue.get()]
    assert response.answer == "hello"
    assert chunks[0].tool_call_name == "search"
    assert chunks[1].session_id == "session-new"
    assert chunks[2].chunk["result"] == "hello"
    if resume:
        assert agent.reply_kwargs == {"resume": "session-old"}
    else:
        assert agent.reply_kwargs == {"job_tools": ["search", "shell"], "native_tools": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_studio_lists_only_readable_workspace_documents(tmp_path, storage):
    config = resolve_app_config(config="studio", workspace_dir=str(tmp_path), log_to_file=False, log_config=False)
    config["components"]["storage"] = {"local": {"backend": storage}}
    async with Application(**config) as app:
        note = "remefs://daily/a%20b.md"
        for path in (note, "remefs://digest/b.txt", "remefs://daily/.private.md", "remefs://daily/c.bin"):
            assert (await app.run_job("write", path=path, content="note")).success
        result = await app.run_job("list_workspace", path="remefs://")
        assert result.success, result
        assert set(result.answer["items"]) == {note, "remefs://digest/b.txt"}
        result = await app.run_job("list_workspace", path="remefs://daily", include_hidden=True)
        assert set(result.answer["items"]) == {note, "remefs://daily/.private.md"}
        result = await app.run_job("list_workspace", path="remefs://", _allowed_paths=["daily/a b.md"])
        if storage == "local":
            assert result.answer == {"items": [note], "truncated": False}
        else:
            # A host path cannot grant reads on a virtual volume.
            assert not result.success and "not authorized" in result.answer
        assert not (await app.run_job("list_workspace", path="remefs://../private")).success
