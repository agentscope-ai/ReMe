"""AgentScope backend for the unified agent wrapper."""

import asyncio
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from functools import cached_property
from pathlib import Path
from typing import Any

from agentscope.agent import (
    Agent,
    ContextConfig,
    InjectionConfig,
    ModelConfig,
    ReActConfig,
)
from agentscope.event import ModelCallEndEvent, ReplyEndEvent
from agentscope.message import Msg, UserMsg
from agentscope.permission import (
    PermissionMode,
)
from agentscope.state import AgentState
from agentscope.tool import (
    Glob,
    Grep,
    Read,
    ToolBase,
    Toolkit,
)
from pydantic import Field

from ....core.agent_environment import agent_timezone
from ....core.agent_sessions import SessionOwner, agent_root
from ....core.dependencies import Ref
from ....core.registry import register
from ....schema.agent import AgentChunk, AgentOutcome, TokenUsage
from ....utils.concurrency import finish_cleanup
from ...as_llm import BaseAsLLM
from ...as_llm.hosted_search import SearchModelMixin
from ..base import BaseAgentWrapper, WrapperSettings
from . import events, tools
from .session_store import DEFAULT_SESSION_MAX_BYTES, AsSessionStore


class AgentModelConfig(ModelConfig, extra="forbid"):
    pass


class AgentContextConfig(ContextConfig, extra="forbid"):
    pass


class AgentReActConfig(ReActConfig, extra="forbid"):
    pass


class AgentScopeSettings(WrapperSettings):
    sandbox: str | None = None
    session_id: str | None = None
    session_retention_days: int = 0
    session_max_bytes: int = Field(default=DEFAULT_SESSION_MAX_BYTES, gt=0, strict=True)
    model_options: AgentModelConfig = Field(default_factory=AgentModelConfig, alias="model_config")
    context_config: AgentContextConfig = Field(default_factory=AgentContextConfig)
    react_config: AgentReActConfig = Field(default_factory=AgentReActConfig)
    permission_mode: str | None = None
    builtin_tools: Any = None
    tools: Any = None
    toolkit: Any = None
    sequential_tool_calls: bool = False

    def options(self):
        options = super().options()
        for name in ("session_retention_days", "session_max_bytes", "model_config", "context_config", "react_config"):
            options.pop(name, None)
        return options


@register("agentscope")
class AsAgentWrapper(BaseAgentWrapper):
    """Agent wrapper backed by AgentScope."""

    as_llm = Ref(BaseAsLLM)

    SDK_PACKAGE = "agentscope"
    _CALL_OPTIONS = BaseAgentWrapper._CALL_OPTIONS | {"session_id"}
    settings_model = AgentScopeSettings

    def _init(self) -> None:
        super()._init()
        self.model_config = self.settings.model_options
        self.context_config = self.settings.context_config
        self.react_config = self.settings.react_config
        self.session_retention_days = self.settings.session_retention_days
        self._session_cleanup_done = False

    @property
    def session_path(self) -> Path:
        return AsSessionStore.directory(agent_root(self), ".agentscope", self.name)

    @cached_property
    def _sessions(self) -> AsSessionStore:
        return AsSessionStore(self.session_path, max_bytes=self.settings.session_max_bytes)

    def _cleanup_expired_sessions(self) -> None:
        """Delete persisted session files older than ``session_retention_days``."""
        if self._session_cleanup_done or self.session_retention_days <= 0:
            self._session_cleanup_done = True
            return

        session_path = self.session_path
        if not session_path.is_dir():
            self._session_cleanup_done = True
            return

        cutoff = time.time() - self.session_retention_days * 24 * 60 * 60
        removed = 0
        for path in session_path.glob("*/state.json"):
            try:
                if path != self._sessions.path(path.parent.name) or self._sessions.in_use(path.parent.name):
                    continue
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
                    SessionOwner(self).path(path.parent.name).unlink(missing_ok=True)
                    path.parent.rmdir()
                    removed += 1
            except (OSError, ValueError) as exc:
                self.logger.warning(f"Failed to clean expired AgentScope session {path}: {exc}")

        if removed:
            self.logger.info(
                f"Cleaned {removed} AgentScope session(s) older than {self.session_retention_days} day(s)",
            )
        self._session_cleanup_done = True

    def _create_agent(self, *, options: dict[str, Any], **kwargs: Any) -> Agent:
        """Construct the SDK agent while subclasses reuse the application's tool and session wiring."""
        del options
        return Agent(**kwargs)

    async def _build_agent(self, inputs: Any, *, state: AgentState | None = None, **kwargs) -> tuple[Agent, Any]:
        """Build an Agent instance from kwargs. Returns (agent, processed_inputs)."""
        sandbox = kwargs.get("sandbox")
        if sandbox not in (None, "full-access", "read-only"):
            raise ValueError(f"AgentScope supports full-access and read-only, got sandbox={sandbox!r}")
        model = self.as_llm.model if self.as_llm else None
        if model is None:
            raise ValueError("AsAgentWrapper requires a bound as_llm component with a valid model.")

        self._cleanup_expired_sessions()

        job_tools = tools.bind_tools(kwargs["bound_tools"])
        native_tools_enabled = kwargs["native_tools"]
        hosted_tools = (kwargs.get("tools") or []) if native_tools_enabled else []
        if isinstance(model, SearchModelMixin):
            model = model.for_turn(hosted_tools, kwargs.get("effort"))
        elif hosted_tools:
            raise ValueError("Hosted web_search requires an openai_response or anthropic model.")
        sequential_tool_calls = bool(kwargs.get("sequential_tool_calls", True))
        builtin_tools = kwargs.get("builtin_tools", "all") if native_tools_enabled else []
        native_tools: list[ToolBase] = tools.builtin_tools(
            builtin_tools,
            cwd=str(self.cwd),
            environment=self.subprocess_environment,
            sequential_tool_calls=sequential_tool_calls,
        )
        read_only = sandbox == "read-only"
        if read_only:
            # AgentScope has no Codex-style command sandbox; omit write/exec
            # builtins and retain only the explicitly bound framework tools.
            native_tools = [tool for tool in native_tools if isinstance(tool, (Read, Glob, Grep))]
        native_tools.extend(job_tools)
        toolkit = kwargs.get("toolkit") if native_tools_enabled and not read_only else None
        if toolkit is None:
            toolkit = Toolkit(tools=native_tools)
        elif native_tools:
            basic, *groups = toolkit.tool_groups
            toolkit = Toolkit(
                tools=[*basic.tools, *native_tools],
                mcps=basic.mcps,
                skills_or_loaders=basic.skills_or_loaders,
                tool_groups=groups,
                meta_tool_response_template=toolkit.meta_tool_response_template,
                skill_instruction_template=toolkit.skill_instruction_template,
            )

        if state is None:
            async with self._open_session(kwargs) as initial:
                state = initial

        agent = self._create_agent(
            options=kwargs,
            name=self.name,
            system_prompt=kwargs["system_prompt"],
            model=model,
            toolkit=toolkit,
            state=state,
            injection_config=InjectionConfig(
                inject_runtime_state=not kwargs["isolated"], timezone=agent_timezone(self.app)
            ),
            model_config=self.model_config.model_copy(),
            context_config=self.context_config.model_copy(),
            react_config=self.react_config.model_copy(),
        )

        if isinstance(inputs, str):
            inputs = UserMsg(name="user", content=inputs)

        return agent, inputs

    async def _finish_reply(
        self,
        agent: Agent,
        last_msg: Msg,
        native_end: dict | None,
        output_schema: dict | None,
        model_reason: str | None,
    ) -> AgentOutcome:
        """Preserve the native message and optional structured-model response."""
        usage = TokenUsage.from_provider(last_msg.usage) if last_msg.usage is not None else None

        raw = {"message": last_msg.model_dump(mode="json")}
        reason = native_end["finished_reason"] if native_end else None
        # AgentScope may mark the reply completed even when the last model call was filtered.
        if reason == "completed" and model_reason == "content_filter":
            reason = model_reason
        structured_output = last_msg.structured_output

        if usage is None:
            self.logger.error("AgentScope did not return token usage; token accounting is unavailable for this reply.")

        if reason == "completed" and output_schema is not None:
            res = await agent.model.generate_structured_output(
                messages=agent.state.context,
                structured_model=output_schema,
            )
            raw["structured_response"] = self._serialize(res)
            structured_output = res.content
            reason = res.finished_reason
            if res.usage is None:
                usage = None
                self.logger.error(
                    "AgentScope did not return structured-output token usage; token accounting is unavailable.",
                )
            elif usage is not None:
                usage = TokenUsage.combine([usage, TokenUsage.from_provider(res.usage)])

        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError()
        status = "completed"
        error = None
        if reason is None:
            status = "waiting"
        elif reason == "interrupted":
            status = "interrupted"
        elif reason != "completed":
            status = "failed"
            detail = native_end["error"] if native_end else None
            error = detail["message"] if detail else f"AgentScope reply ended: {reason}"
        return self._reply_result(
            session_id=agent.state.session_id,
            result=last_msg.get_text_content(),
            structured_output=structured_output,
            usage=usage,
            status=status,
            error=error,
            raw=raw,
        )

    def _open_session(self, options):
        owner = None if options["isolated"] else SessionOwner(self)
        return self._sessions.open(options, PermissionMode(options.get("permission_mode", "bypass")), owner=owner)

    async def _create_session(self, **kwargs) -> str:
        """Persist a fresh state or independent live snapshot without calling a model."""
        if kwargs["isolated"]:
            raise ValueError("An isolated AgentScope wrapper cannot persist a session. Use reply or reply_stream.")
        async with self._open_session(kwargs) as state:
            await self._sessions.save(state)
            return state.session_id

    async def get_session_path(self, session_id: str) -> Path:
        """Resolve the contained native state file, including before its first write."""
        path = self._sessions.path(session_id)
        if path.exists() or self._sessions.in_use(session_id):
            await SessionOwner(self).check(path.parent.name)
        return path

    async def _reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[AgentChunk, None]:
        """Execute once, streaming native events followed by the complete outcome."""
        async with self._open_session(kwargs) as state:
            agent, inputs = await self._build_agent(inputs, state=state, **kwargs)
            search_events = agent.model.search_events if isinstance(agent.model, SearchModelMixin) else None
            last_msg = native_end = result = None
            turn_id = None
            model_reason = None
            try:
                async with aclosing(agent.reply_stream(inputs, yield_final_msg=True)) as stream:
                    async for event in stream:
                        for chunk in events.search_chunks(search_events, agent.state.session_id, turn_id):
                            yield chunk
                        if isinstance(event, Msg):
                            last_msg = event
                            continue
                        if isinstance(event, ReplyEndEvent):
                            native_end = event.model_dump(mode="json")
                            turn_id = event.reply_id
                            continue
                        if isinstance(event, ModelCallEndEvent):
                            model_reason = event.finished_reason
                            chunk = AgentChunk.from_usage(
                                TokenUsage.from_provider(event),
                                turn_id=event.reply_id,
                                message_id=event.reply_id,
                                metadata={"native": event.model_dump(mode="json")},
                            )
                        else:
                            chunk = events.event_to_chunk(event)
                        chunk.session_id = chunk.session_id or agent.state.session_id
                        turn_id = chunk.turn_id or turn_id
                        yield chunk
                if last_msg is None:
                    raise RuntimeError("AgentScope final message not received")
                if native_end is None and last_msg.finished_reason is not None:
                    raise RuntimeError("AgentScope reply_end not received")
                result = await self._finish_reply(
                    agent, last_msg, native_end, kwargs.get("output_schema"), model_reason
                )
            finally:
                if not kwargs["isolated"]:
                    try:
                        await finish_cleanup(self._sessions.save(agent.state))
                    except (OSError, ValueError) as exc:
                        if result is None:
                            raise
                        result.update(status="failed", error=f"Could not save AgentScope session: {exc}")
        assert result is not None
        reply_id = native_end["reply_id"] if native_end else None
        yield self._reply_end(
            result,
            reply_id or last_msg.id,
            message_id=reply_id,
            metadata={"native": native_end} if native_end else {},
        )
