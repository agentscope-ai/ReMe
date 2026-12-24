"""AgentScope backend for the unified agent wrapper."""

import asyncio
import os
import signal
import subprocess
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing, suppress
from pathlib import Path
from typing import Any, Literal

from agentscope.agent import Agent, ContextConfig, InjectionConfig, ModelConfig, ReActConfig
from agentscope.event import (
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ExceedMaxItersEvent,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from agentscope.message import Base64Source, DataBlock, Msg, TextBlock, UserMsg
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionMode,
)
from agentscope.state import AgentState
from agentscope.tool import (
    Bash,
    Edit,
    ExecResult,
    FunctionTool,
    Glob,
    Grep,
    LocalBackend,
    Read,
    ToolBase,
    ToolChunk,
    Toolkit,
    Write,
)

from .....core.job_scope import agent_tool_definition, agent_tools, invoke_tool, tool_name
from .....core.registry import R
from .....enumeration import ChunkEnum
from .....schema import AgentReply, StreamChunk, TokenUsage
from .....schema.stream_chunk import stream_status
from .....utils.concurrency import finish_cleanup
from .....utils.mcp import image_content
from ...as_llm import BaseAsLLM
from ...as_llm.hosted_search import SearchModelMixin
from ...environment import agent_timezone
from ..base import BaseAgentWrapper
from .session_store import DEFAULT_SESSION_MAX_BYTES, AsSessionStore


class WorkspaceBackend(LocalBackend):
    """Local backend pinned to the agent cwd and configured environment.

    Some AgentScope builtin tools use ``backend.getcwd()`` for default search
    paths or safety checks. Pinning it here keeps those operations aligned with
    the cwd passed to Bash. Tools that require absolute file paths still keep
    their own validation behavior. Subprocesses receive the startup environment
    captured in ``ApplicationConfig.environment`` in addition to the parent
    process environment.
    """

    def __init__(self, cwd: str, environment: dict[str, str] | None = None) -> None:
        super().__init__()
        self._workspace_cwd = cwd
        self._environment = {**os.environ, **(environment or {})}

    async def getcwd(self) -> str:
        """Return the configured workspace directory."""
        return self._workspace_cwd

    async def exec_shell(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run a local subprocess with the configured agent environment."""
        kwargs: dict[str, Any] = {
            "env": self._environment,
            "stderr": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
        }
        if cwd is not None:
            kwargs["cwd"] = cwd
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        else:
            kwargs["start_new_session"] = True

        try:
            process = await asyncio.create_subprocess_exec(*command, **kwargs)
        except (FileNotFoundError, NotADirectoryError, OSError) as exc:
            return ExecResult(exit_code=127, stdout=b"", stderr=str(exc).encode("utf-8"))

        async def stop():
            with suppress(ProcessLookupError):
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            await process.communicate()

        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            await finish_cleanup(stop())
            if isinstance(exc, asyncio.CancelledError):
                raise
            return ExecResult(exit_code=-1, stdout=b"", stderr=b"timed out")
        return ExecResult(exit_code=process.returncode or 0, stdout=stdout, stderr=stderr)


class BypassAnalysisBash(Bash):
    """Bash variant that delegates permission decisions to PermissionEngine.

    AgentScope's built-in Bash performs bypass-immune static analysis before
    the engine can apply `permission_mode: bypass`. For this app we want the
    configured permission mode to be authoritative.
    """

    async def check_permissions(
        self,
        _tool_input: dict[str, Any],
        _context: PermissionContext,
    ) -> PermissionDecision:
        """Bypass Bash static analysis and let the permission engine decide."""
        return PermissionDecision(
            behavior=PermissionBehavior.PASSTHROUGH,
            message="Bash static analysis skipped; delegating to permission engine.",
        )


@R.register("agentscope")
class AsAgentWrapper(BaseAgentWrapper):
    """Agent wrapper backed by AgentScope framework."""

    SDK_PACKAGE = "agentscope"
    _CALL_OPTIONS = BaseAgentWrapper._CALL_OPTIONS | {"session_id"}
    _CONFIG_OPTIONS = BaseAgentWrapper._CONFIG_OPTIONS | {
        "permission_mode",
        "builtin_tools",
        "tools",
        "toolkit",
        "sequential_tool_calls",
    }

    @staticmethod
    def _agentscope_usage(usage: Any) -> TokenUsage:
        """Normalize AgentScope's portable input/output usage."""
        return TokenUsage.from_provider(usage)

    def __init__(
        self,
        as_llm: str = "default",
        session_retention_days: int = 0,
        session_max_bytes: int = DEFAULT_SESSION_MAX_BYTES,
        model_config: dict | None = None,
        context_config: dict | None = None,
        react_config: dict | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.as_llm = self.bind(as_llm, BaseAsLLM, optional=False)
        self.model_config = ModelConfig.model_validate({} if model_config is None else model_config, extra="forbid")
        self.context_config = ContextConfig.model_validate(
            {} if context_config is None else context_config, extra="forbid"
        )
        self.react_config = ReActConfig.model_validate({} if react_config is None else react_config, extra="forbid")
        self.session_retention_days = int(session_retention_days)
        self._session_cleanup_done = False
        self._sessions = self._session_store(session_max_bytes)

    def _session_store(self, max_bytes: int) -> AsSessionStore:
        """Share writer locks with peers, excluding the instance being replaced."""
        if self.app_context:
            for name, peer in self.app_context.components.get(self.component_type, {}).items():
                if name == self.name or not isinstance(peer, AsAgentWrapper):
                    continue
                if peer._sessions.files.max_bytes != max_bytes:
                    raise ValueError("AgentScope wrappers sharing sessions must use the same session_max_bytes")
                return peer._sessions
        return AsSessionStore(self.session_path, max_bytes=max_bytes)

    def _job_tools(self, options):
        jobs = self._bound_tools(options)
        injected = options.get("injected_job_kwargs") or {}
        names = frozenset(job.name for job in jobs)

        def bind(job):
            async def invoke(**arguments):
                result = await invoke_tool(job, arguments, injected, names)
                if not result.success:
                    raise ValueError(str(result.answer))
                value, previews = result.tool_content(job.result_kind)
                blocks = [TextBlock(text=value)] if value is not None else []
                for preview in previews:
                    image = image_content(preview)
                    blocks.append(DataBlock(source=Base64Source(data=image.data, media_type=image.mime_type)))
                return ToolChunk(content=blocks)

            description, parameters = agent_tool_definition(job, injected)
            return FunctionTool(
                invoke,
                name=tool_name(job.name),
                description=description,
                input_schema=parameters,
                is_concurrency_safe=False,
            )

        return [bind(job) for job in jobs]

    def _builtin_tools(
        self,
        names: list[str] | Literal["all"],
        *,
        sequential_tool_calls: bool = False,
    ) -> list[ToolBase]:
        """Return selected AgentScope built-in tools rooted at ``self.cwd``."""
        cwd = str(self.cwd)
        backend = WorkspaceBackend(cwd, self.subprocess_environment)
        factories = {
            "bash": lambda: BypassAnalysisBash(cwd=cwd, backend=backend),
            "edit": lambda: Edit(backend=backend),
            "glob": lambda: Glob(backend=backend),
            "grep": lambda: Grep(backend=backend),
            "read": lambda: Read(backend=backend),
            "write": lambda: Write(backend=backend),
        }
        if names != "all" and not isinstance(names, list):
            raise ValueError("builtin_tools must be a list of tool names or 'all'")

        tools: list[ToolBase] = []
        for name in factories if names == "all" else names:
            key = name.lower()
            if key not in factories:
                allowed = ", ".join(factories)
                raise ValueError(f"Unknown builtin tool {name!r}; expected one of: {allowed}")
            tools.append(factories[key]())

        if sequential_tool_calls:
            for tool in tools:
                tool.is_concurrency_safe = False
        return tools

    @property
    def session_path(self) -> Path:
        """Directory used for persisted AgentScope sessions."""
        return self.agent_root / ".agentscope"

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
        """Construct the SDK agent while subclasses reuse ReMe's tool and session wiring."""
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

        job_tools = self._job_tools(kwargs)
        native_tools_enabled = kwargs.get("native_tools", self.native_tools)
        hosted_tools = (kwargs.get("tools") or []) if native_tools_enabled else []
        if isinstance(model, SearchModelMixin):
            model = model.for_turn(hosted_tools, kwargs.get("effort"))
        elif hosted_tools:
            raise ValueError("Hosted web_search requires an openai_response or anthropic model.")
        sequential_tool_calls = bool(kwargs.get("sequential_tool_calls", True))
        builtin_tools = kwargs.get("builtin_tools", "all") if native_tools_enabled else []
        native_tools = self._builtin_tools(builtin_tools, sequential_tool_calls=sequential_tool_calls)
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
            async with self._sessions.open(kwargs, PermissionMode(kwargs.get("permission_mode", "bypass"))) as initial:
                state = initial

        agent = self._create_agent(
            options=kwargs,
            name=self.name,
            system_prompt=self.system_prompt,
            model=model,
            toolkit=toolkit,
            state=state,
            injection_config=InjectionConfig(
                inject_runtime_state=agent_tools.get() is None, timezone=agent_timezone(self.app_context)
            ),
            model_config=self.model_config.model_copy(),
            context_config=self.context_config.model_copy(),
            react_config=self.react_config.model_copy(),
        )

        if isinstance(inputs, str):
            inputs = UserMsg(name="user", content=inputs)

        return agent, inputs

    async def _finish_reply(self, agent: Agent, last_msg: Msg, kwargs: dict) -> AgentReply:
        """Preserve the native message and optional structured-model response."""
        usage = self._agentscope_usage(last_msg.usage) if last_msg.usage is not None else None

        message = last_msg.model_dump(mode="json")
        raw = {"message": message}
        reason = message["finished_reason"]
        status = "completed"
        error = None
        if reason is None:
            status = "waiting"
        elif reason == "interrupted":
            status = "interrupted"
        elif reason != "completed":
            status = "failed"
            error = (message.get("error") or {}).get("message") or f"AgentScope reply ended: {reason}"
        structured_output = message.get("structured_output")

        if usage is None:
            self.logger.error("AgentScope did not return token usage; token accounting is unavailable for this reply.")

        try:
            output_schema: dict | None = kwargs.get("output_schema")
            if status == "completed" and output_schema is not None:
                assert self.as_llm is not None, "AsAgentWrapper requires a bound as_llm component with a valid model."
                model = getattr(agent, "model", None) or self.as_llm.model
                assert model is not None, "AsAgentWrapper requires a bound as_llm component with a valid model."
                res = await model.generate_structured_output(
                    messages=agent.state.context,
                    structured_model=output_schema,
                )
                raw["structured_response"] = self._serialize(res)
                structured_output = res.content
                if raw["structured_response"]["finished_reason"] == "interrupted":
                    status = "interrupted"
                if res.usage is None:
                    usage = None
                    self.logger.error(
                        "AgentScope did not return structured-output token usage; token accounting is unavailable.",
                    )
                elif usage is not None:
                    usage = TokenUsage.combine([usage, self._agentscope_usage(res.usage)])
        finally:
            if usage is not None:
                self._record_token_usage(usage)

        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError()
        return self._reply_result(
            session_id=agent.state.session_id,
            result=last_msg.get_text_content(),
            structured_output=structured_output,
            usage=usage,
            status=status,
            error=error,
            raw=raw,
        )

    async def _create_session(self, **kwargs) -> str:
        """Persist a fresh state or independent live snapshot without calling a model."""
        async with self._sessions.open(kwargs, PermissionMode(kwargs.get("permission_mode", "bypass"))) as state:
            await self._sessions.save(state)
            return state.session_id

    async def get_session_path(self, session_id: str) -> Path:
        """Resolve the contained native state file, including before its first write."""
        return self._sessions.path(session_id)

    # ----- StreamChunk conversion -------------------------------------------

    @classmethod
    # pylint: disable=too-many-return-statements
    def _event_to_chunk(cls, event: Any) -> StreamChunk:
        """Normalize block operations while retaining native fields and unknown events."""
        native = event.model_dump(mode="json")
        operation = (
            "start" if str(event.type).endswith("START") else "end" if str(event.type).endswith("END") else "delta"
        )
        metadata = {"native": native}
        common = {
            "event": operation,
            "turn_id": getattr(event, "reply_id", None),
            "message_id": getattr(event, "reply_id", None),
            "chunk": None,
            "metadata": metadata,
        }
        if isinstance(event, ReplyStartEvent):
            return cls._chunk(ChunkEnum.REPLY_START, **common, session_id=event.session_id, status="running")
        if isinstance(event, ReplyEndEvent):
            metadata["finished_reason"] = native["finished_reason"]
            metadata["error"] = (native.get("error") or {}).get("message")
            return cls._chunk(
                ChunkEnum.REPLY_END,
                **common,
                session_id=event.session_id,
                status=stream_status(event.finished_reason) or "waiting",
            )

        for classes, chunk_type in (
            ((TextBlockStartEvent, TextBlockDeltaEvent, TextBlockEndEvent), ChunkEnum.CONTENT),
            ((ThinkingBlockStartEvent, ThinkingBlockDeltaEvent, ThinkingBlockEndEvent), ChunkEnum.THINK),
            ((DataBlockStartEvent, DataBlockDeltaEvent, DataBlockEndEvent), ChunkEnum.DATA),
            ((ToolCallStartEvent, ToolCallDeltaEvent, ToolCallEndEvent), ChunkEnum.TOOL_CALL),
            (
                (ToolResultStartEvent, ToolResultTextDeltaEvent, ToolResultDataDeltaEvent, ToolResultEndEvent),
                ChunkEnum.TOOL_RESULT,
            ),
        ):
            if isinstance(event, classes):
                common["chunk"] = getattr(event, "delta", getattr(event, "text", getattr(event, "data", None)))
                if getattr(event, "url", None):
                    common["chunk"] = {"url": event.url}
                return cls._chunk(
                    chunk_type,
                    **common,
                    block_id=getattr(event, "block_id", None),
                    tool_call_id=getattr(event, "tool_call_id", None),
                    tool_call_name=getattr(event, "tool_call_name", None),
                    media_type=getattr(event, "media_type", None),
                    status=stream_status(getattr(event, "state", None)),
                )
        if isinstance(event, ModelCallStartEvent):
            return cls._chunk(ChunkEnum.USAGE, **common)
        if isinstance(event, ModelCallEndEvent):
            usage = TokenUsage(input_tokens=event.input_tokens, output_tokens=event.output_tokens)
            common["chunk"] = usage.model_dump()
            metadata["usage"] = usage.model_dump()
            return cls._chunk(
                ChunkEnum.USAGE,
                **common,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
            )
        if isinstance(event, ExceedMaxItersEvent):
            common["chunk"] = "Exceeded max iterations"
            return cls._chunk(ChunkEnum.ERROR, **common)
        common["chunk"] = native
        common["event"] = "end"
        approval = str(event.type) in {"REQUIRE_USER_CONFIRM", "REQUIRE_EXTERNAL_EXECUTION"}
        return cls._chunk(
            ChunkEnum.APPROVAL if approval else ChunkEnum.DATA,
            **common,
            status="waiting" if approval else None,
        )

    @classmethod
    def _search_chunks(cls, events, session_id, turn_id):
        while events:
            kind, identifier, native = events.popleft()
            action = native.get("action") or {"type": "search", **native.get("input", {})}
            content = native.get("content", action.get("sources", []))
            failed = native.get("status") == "failed" or (
                isinstance(content, dict) and content.get("type") == "web_search_tool_result_error"
            )
            if isinstance(content, list):
                content = [{k: v for k, v in row.items() if k != "encrypted_content"} for row in content]
            payload = {"type": "webSearch"}
            if native.get("type") != "web_search_tool_result":
                payload["action"] = action
            if kind == "result":
                payload["result"] = content
            yield cls._chunk(
                ChunkEnum.TOOL_CALL if kind == "call" else ChunkEnum.TOOL_RESULT,
                event="start" if kind == "call" else "end",
                session_id=session_id,
                turn_id=turn_id,
                message_id=turn_id,
                tool_call_id=identifier,
                tool_call_name="web_search",
                status="running" if kind == "call" else "failed" if failed else "completed",
                chunk=payload,
                metadata={"native": native},
            )

    async def _reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Execute once, streaming native events followed by the complete outcome."""
        async with self._sessions.open(kwargs, PermissionMode(kwargs.get("permission_mode", "bypass"))) as state:
            agent, inputs = await self._build_agent(inputs, state=state, **kwargs)
            search_events = agent.model.search_events if isinstance(agent.model, SearchModelMixin) else None
            last_msg, terminal = None, None
            turn_id = None
            model_usages = []
            finishing = False
            try:
                async with aclosing(agent.reply_stream(inputs, yield_final_msg=True)) as stream:
                    async for event in stream:
                        for chunk in self._search_chunks(search_events, agent.state.session_id, turn_id):
                            yield chunk
                        if isinstance(event, Msg):
                            last_msg = event
                            continue
                        if isinstance(event, ModelCallEndEvent):
                            model_usages.append(self._agentscope_usage(event))
                        chunk = self._event_to_chunk(event)
                        chunk.session_id = chunk.session_id or agent.state.session_id
                        turn_id = chunk.turn_id or turn_id
                        if isinstance(event, ReplyEndEvent):
                            terminal = chunk
                        else:
                            yield chunk
                if last_msg is None:
                    raise RuntimeError("AgentScope final message not received")
                if terminal is None:
                    if last_msg.finished_reason is not None:
                        raise RuntimeError("AgentScope reply_end not received")
                    terminal = self._chunk(
                        ChunkEnum.REPLY_END,
                        event="end",
                        chunk=None,
                        session_id=agent.state.session_id,
                        turn_id=last_msg.id,
                        status="waiting",
                    )
                finishing = True
                result = await self._finish_reply(agent, last_msg, kwargs)
                terminal.chunk = {key: value for key, value in result.items() if key != "events"}
                terminal.status = result["status"]
                terminal.metadata["error"] = result["error"]
            finally:
                if not finishing and model_usages:
                    self._record_token_usage(TokenUsage.combine(model_usages))
                try:
                    await finish_cleanup(self._sessions.save(agent.state))
                except (OSError, ValueError) as exc:
                    if not finishing or terminal is None or not isinstance(terminal.chunk, dict):
                        raise
                    error = f"Could not save AgentScope session: {exc}"
                    terminal.status = "failed"
                    terminal.metadata["error"] = error
                    terminal.chunk.update(status="failed", error=error)
        yield terminal
