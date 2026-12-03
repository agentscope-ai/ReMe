"""Remy's foreground conversation workflow and native output relay."""

import asyncio
from time import monotonic
from uuid import uuid4

from ..base import BaseAgentStep, ActivityTracker
from ....core.registry import R
from ....enumeration import ChunkEnum
from ....schema import AgentActivity, collect_reply
from ....schema.agent_view import AskAgentRequest


class BaseChatAgentStep(BaseAgentStep):
    """Prepare the formal Chat binding independently of a reminder fork's tools."""

    async def ensure_session(self, *, new=False):
        """Prepare a primary session using the role's execution binding."""
        return await self.agent_runtime.ensure_session(self.agent_runtime.session_options(), new=new)

    async def new_session(self, *, expected_session_id=None):
        """Rotate the foreground conversation only while Chat is idle."""
        runtime = self.agent_runtime
        if runtime.busy:
            raise RuntimeError("Chat Agent is busy; retry after its turn completes")
        async with runtime.chat_turn():
            current = await runtime.current_session()
            previous = current.session_id if current else None
            if expected_session_id is not None and expected_session_id != previous:
                self.logger.info(f"Chat session already changed expected={expected_session_id} current={previous}")
                return previous
            identifier = await self.ensure_session(new=True)
            reason = "history_unavailable" if expected_session_id else "user_requested"
            self.logger.info(f"Chat session rotated previous={previous} new={identifier} reason={reason}")
            return identifier

    async def chat(self, query, *, on_chunk=None):
        """Run one foreground turn within a scoped set of native skills."""
        runtime = self.agent_runtime
        started = monotonic()
        async with runtime.chat_turn():
            acquired = monotonic()
            options = self.agent_runtime.session_options()
            async with runtime.agent_wrapper.skill_scope(**options) as options:
                prepared = monotonic()
                session_id = await runtime.ensure_session(options)
                self.logger.debug(
                    f"Chat setup session={session_id} lock_ms={(acquired - started) * 1000:.0f} "
                    f"skills_ms={(prepared - acquired) * 1000:.0f} session_ms={(monotonic() - prepared) * 1000:.0f}",
                )
                return await self.stream_reply(query, session_id=session_id, on_chunk=on_chunk, **options)

    async def stream_reply(self, query, *, session_id, on_chunk=None, **options):
        """Relay portable model events while retaining the Runtime live snapshot."""
        runtime = self.agent_runtime
        tracker = ActivityTracker(
            AgentActivity(
                session_id=session_id,
                execution_session_id=session_id,
                turn_id=uuid4().hex,
                phase="thinking",
                started_at=runtime.now(),
            ),
        )
        runtime.activity = tracker.activity

        started = monotonic()
        first = {ChunkEnum.REPLY_START, ChunkEnum.CONTENT}

        async def observe(chunk):
            if chunk.chunk_type in first:
                first.remove(chunk.chunk_type)
                self.logger.debug(
                    f"Chat session={session_id} {chunk.chunk_type}_ms={(monotonic() - started) * 1000:.0f}",
                )
            if chunk.chunk_type == ChunkEnum.ERROR and chunk.metadata.get("will_retry") is not True:
                self.context.stream_error = str(chunk.chunk)
            if chunk.turn_id:
                tracker.activity = tracker.activity.model_copy(
                    update={"turn_id": chunk.turn_id, "execution_session_id": chunk.session_id or session_id},
                )
            runtime.activity = tracker.update(chunk)
            publish(chunk)
            value = chunk.model_copy(update={"session_id": chunk.session_id or session_id})
            if on_chunk is not None:
                await on_chunk(value)
            elif self.context.stream:
                await self.context.add_stream_chunk(value)

        try:
            with runtime.live_turns.observe(runtime.name, session_id, query) as publish:
                result = await collect_reply(
                    runtime.agent_wrapper.reply_stream(query, resume=session_id, **options),
                    on_chunk=observe,
                )
        except BaseException as exc:
            phase = "interrupted" if isinstance(exc, asyncio.CancelledError) else "failed"
            runtime.activity = tracker.activity.model_copy(update={"phase": phase, "tool": None})
            if phase == "interrupted":
                self.logger.info(
                    f"Chat agent={runtime.name} session={session_id} turn={tracker.activity.turn_id} "
                    f"result=interrupted reason={str(exc) or 'caller cancelled'}",
                )
            raise
        response = self.context.response
        response.success = result["status"] == "completed" and self.context.stream_error is None
        response.answer = result["result"]
        response.metadata.update(result, agent_name=runtime.name)
        return response


@R.register("chat_agent_step")
class ChatAgentStep(BaseChatAgentStep):
    """Run one foreground turn; the service stream owns transport termination."""

    async def execute(self):
        request = AskAgentRequest.model_validate(self.parameters())
        if request.agent_name != self.agent_runtime.name or not request.query.strip():
            raise ValueError("Chat execution requires Remy and a nonblank query")
        self.require_paths(self.workspace_path)
        return await self.chat(request.query, on_chunk=self.context.get("_on_chunk"))
