"""Claude Code SDK backend for the unified agent wrapper."""

import asyncio
import os
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .....constants import REME_IPV4_LOOPBACK_HOST
from .....core.job_scope import agent_tool_definition, agent_tools, invoke_tool
from .....core.registry import R
from .....enumeration import ChunkEnum
from .....schema import AgentReply, StreamChunk
from .....utils.concurrency import finish_cleanup
from ...anthropic_relay import BaseAnthropicRelay
from ..base import BaseAgentWrapper
from . import events
from .sessions import CcSessions, SessionData

if TYPE_CHECKING:
    from .....jobs import BaseJob


@R.register("claude_code")
class CcAgentWrapper(BaseAgentWrapper):
    """Agent wrapper backed by Claude Code SDK."""

    SDK_PACKAGE = "claude-agent-sdk"
    MCP_SERVER_NAME = "reme"
    _CALL_OPTIONS = BaseAgentWrapper._CALL_OPTIONS | {"session_id", "model", "continue_conversation"}

    @staticmethod
    def _sdk_options():
        from claude_agent_sdk import ClaudeAgentOptions

        # ReMe owns the role, Skill catalog and structured output schema.
        return {field.name for field in fields(ClaudeAgentOptions)} - {"system_prompt", "skills", "output_format"}

    @classmethod
    def config_options(cls):
        return super().config_options() | cls._sdk_options() | {"api_key", "base_url", "sandbox_network_access"}

    def __init__(self, anthropic_relay: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.anthropic_relay = (
            self.bind(anthropic_relay, BaseAnthropicRelay, optional=False) if anthropic_relay else None
        )
        self._warned_relay = False
        self._session_owner: CcSessions | None = None

    @property
    def session_path(self) -> Path:
        """Directory used for persisted Claude Code sessions."""
        return self.agent_root / ".claude"

    @property
    def _sessions(self) -> CcSessions:
        """Share leases among wrappers that own the same local session metadata."""
        root = self.session_path / "claude_sessions"
        if self.app_context is not None:
            stores = self.app_context.metadata.setdefault("__claude_session_owners", {})
            return stores.setdefault(str(root.resolve()), CcSessions(root, self.workspace_path))
        if self._session_owner is None:
            self._session_owner = CcSessions(root, self.workspace_path)
        return self._session_owner

    def _session_defaults(self) -> SessionData:
        """Resolve the default native location without constructing jobs or SDK clients."""
        environment = {**(self.kwargs.get("env") or {}), **self.subprocess_environment}
        config_dir = Path(environment.get("CLAUDE_CONFIG_DIR") or self.session_path).expanduser()
        return SessionData(
            cwd=str(self.cwd.resolve()),
            config_dir=str((self.cwd / config_dir).resolve()),
        )

    @staticmethod
    async def _seed_session(options):
        """Persist an empty native session without invoking a model."""
        from claude_agent_sdk import ClaudeSDKClient, ResultMessage

        async def inputs():
            yield {
                "type": "user",
                "session_id": options.session_id,
                "uuid": str(uuid4()),
                "parent_tool_use_id": None,
                "message": {"role": "user", "content": [{"type": "text", "text": ""}]},
                "isSynthetic": True,
                "shouldQuery": False,
                "client_composed": True,
            }

        async with ClaudeSDKClient(options=options) as client:
            await client.query(inputs())
            async with asyncio.timeout(30):
                async for message in client.receive_messages():
                    if isinstance(message, ResultMessage):
                        if message.is_error or message.subtype != "success":
                            raise RuntimeError(events.result_error_text(message))
                        if message.num_turns or events.usage_from_message(message.usage).total_tokens:
                            raise RuntimeError("Claude session creation unexpectedly invoked a model")
                        return
            raise RuntimeError("Claude session creation receipt not received")

    async def _create_session(self, **kwargs) -> str:
        """Create or CLI-fork without inference, including a source's queued current input.

        The Python SDK's file-copy fork sees only committed transcript records;
        CLI --resume --fork-session also restores the running source's input queue.
        Neither path clones a tool process or interrupts the source execution.
        """
        options = self._build_options("", **{**kwargs, "job_tools": [], "native_tools": False, "output_schema": None})
        session_id = self._target(options)
        if session_id == options.resume:
            if not await self._session_exists(session_id):
                raise FileNotFoundError(f"Claude session not found: {session_id}")
            return session_id
        async with self._sessions.lease(session_id):
            data = await self._location(options)
            if await self._sessions.exists(session_id, data, options.session_store):
                raise FileExistsError(f"Claude session already exists: {session_id}")
            await self._sessions.save(session_id, data)
            await finish_cleanup(self._seed_session(options))
            if not await self._sessions.entries(session_id, data, options.session_store):
                raise RuntimeError("Claude empty session was not persisted")
        return session_id

    def _target(self, options):
        source, target = self._sessions.resolve(
            resume=options.resume, session_id=options.session_id, fork_session=options.fork_session
        )
        options.resume = source
        options.session_id = None if target == source else target
        options.env["CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS"] = "1"
        return target

    async def _location(self, options):
        data = self._sessions.location(options)
        if options.resume:
            data = await self._sessions.load(options.resume, data)
            if options.fork_session and not self._sessions.in_use(options.resume):
                if not await self._sessions.exists(options.resume, data, options.session_store):
                    raise FileNotFoundError(f"Claude session not found: {options.resume}")
            options.env["CLAUDE_CONFIG_DIR"] = data.config_dir
            options.cwd = data.cwd
        return data

    async def _session_exists(self, session_id: str) -> bool:
        """Check live or persisted native state without calling a model."""
        session_id = self._sessions.validate_id(session_id)
        if self._sessions.in_use(session_id):
            return True
        data = await self._sessions.load(session_id, self._session_defaults())
        return await self._sessions.exists(session_id, data, self.kwargs.get("session_store"))

    async def get_session_path(self, session_id: str) -> Path | None:
        """Return the native file, or None for an explicitly configured external store."""
        session_id = self._sessions.validate_id(session_id)
        if self.kwargs.get("session_store") is not None:
            return None
        data = await self._sessions.load(session_id, self._session_defaults())
        return await asyncio.to_thread(self._sessions.native_path, session_id, data)

    @staticmethod
    def _make_tool(job: "BaseJob", injected: dict, names: frozenset[str]):
        from claude_agent_sdk import SdkMcpTool

        from .....utils.mcp import image_content

        async def run_job(args):
            response = await invoke_tool(job, dict(args), injected, names)
            text, previews = response.tool_content(getattr(job, "result_kind", "auto"))
            blocks = [{"type": "text", "text": text}] if text is not None else []
            blocks.extend(image_content(item).model_dump(by_alias=True, exclude_none=True) for item in previews)
            return {"content": blocks, "is_error": not response.success}

        description, parameters = agent_tool_definition(job, injected)
        return SdkMcpTool(
            name=job.name,
            description=description,
            input_schema=parameters,
            handler=run_job,
        )

    def _web_search_mode(self, options):
        if not options.get("native_tools", self.native_tools):
            return "disabled"
        tools = options.get("tools")
        if (
            "WebSearch" in (options.get("disallowed_tools") or ())
            or isinstance(tools, list)
            and "WebSearch" not in tools
        ):
            return "disabled"
        if self.anthropic_relay is None or options.get("base_url"):
            return "direct"
        return "relay" if self.anthropic_relay.endpoint else "unavailable"

    def _build_options(self, inputs: Any, stream: bool = False, **kwargs) -> Any:
        """Build ClaudeAgentOptions from kwargs.

        ``stream=True`` enables ``include_partial_messages`` so that
        ``StreamEvent`` messages are emitted alongside the final
        ``ResultMessage``.
        """
        from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server

        if not isinstance(inputs, str):
            raise NotImplementedError("Only string input is supported for Claude Code.")

        option_kwargs = {key: kwargs[key] for key in self._sdk_options() if key in kwargs}
        option_kwargs["system_prompt"] = {"type": "custom", "prompt": self.system_prompt, "snapshot": False}
        jobs = self._bound_tools(kwargs)
        names = frozenset(job.name for job in jobs)
        injected = kwargs.get("injected_job_kwargs") or {}
        sdk_tools = [self._make_tool(job, injected, names) for job in jobs]
        native_tools = kwargs.get("native_tools", self.native_tools)
        if not native_tools:
            option_kwargs.update(
                tools=[], skills=[], mcp_servers={}, strict_mcp_config=True, plugins=[], setting_sources=[]
            )
        context_batch = agent_tools.get() is not None
        if context_batch:
            # The SDK appends extra CLI flags after --tools. A shared wrapper must
            # not re-enable native tools or bring its own agents into this batch.
            option_kwargs.update(
                allowed_tools=[],
                agents=None,
                extra_args={},
                add_dirs=[],
                hooks=None,
                settings=None,
                verbatim_prompts=True,
            )
        if kwargs.get("sandbox") == "workspace-write":
            network_access = kwargs.get("sandbox_network_access")
            network = {"strictAllowlist": True, "allowedDomains": ["*"] if network_access else []}
            if network_access is False:
                network["deniedDomains"] = ["*"]
            option_kwargs["sandbox"] = {
                "enabled": True,
                "allowUnsandboxedCommands": False,
                "failIfUnavailable": True,
                "network": network,
            }
        elif kwargs.get("sandbox") == "full-access":
            option_kwargs["sandbox"] = {"enabled": False}
        elif kwargs.get("sandbox") == "read-only":
            # Claude separates its command sandbox from the available file tools.
            option_kwargs.pop("sandbox", None)
            requested = option_kwargs.get("tools")
            readers = ["Read", "Glob", "Grep", "WebSearch", "WebFetch"]
            option_kwargs["tools"] = (
                [name for name in requested if name in readers] if isinstance(requested, list) else readers
            )
        if stream:
            option_kwargs["include_partial_messages"] = True
        opts = ClaudeAgentOptions(**option_kwargs)

        opts.env = dict(opts.env)
        opts.env.update(self.subprocess_environment)
        if context_batch:
            # Bare mode skips CLAUDE.md, auto memory and the CLI's environment prompt.
            opts.env["CLAUDE_CODE_SIMPLE"] = "1"
        if not native_tools:
            # Tool search can inject DeferredToolPlaceholder even with an explicit empty tool list.
            opts.env["ENABLE_TOOL_SEARCH"] = "false"
        api_key = kwargs.get("api_key")
        base_url = kwargs.get("base_url")
        if not base_url and self.anthropic_relay is not None:
            base_url = self.anthropic_relay.endpoint or self.anthropic_relay.upstream
            environment = {**os.environ, **opts.env}
            bypass = environment.get("no_proxy") or environment.get("NO_PROXY", "")
            opts.env["no_proxy"] = opts.env["NO_PROXY"] = f"{bypass},{REME_IPV4_LOOPBACK_HOST}".lstrip(",")
        mode = self._web_search_mode(kwargs)
        if mode in ("disabled", "unavailable"):
            opts.disallowed_tools = list(dict.fromkeys([*(opts.disallowed_tools or []), "WebSearch"]))
        if mode == "unavailable" and not self._warned_relay:
            self.logger.warning("Anthropic relay unavailable; using the upstream without WebSearch")
            self._warned_relay = True
        extra_env_dict = {
            "ANTHROPIC_AUTH_TOKEN": api_key if isinstance(api_key, str) else "",
            "ANTHROPIC_BASE_URL": base_url if isinstance(base_url, str) else "",
        }
        if opts.model:
            extra_env_dict.update(
                {
                    "ANTHROPIC_MODEL": opts.model,
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL": opts.model,
                    "ANTHROPIC_DEFAULT_SONNET_MODEL": opts.model,
                    "ANTHROPIC_DEFAULT_OPUS_MODEL": opts.model,
                },
            )
        opts.env.update(extra_env_dict)
        self.session_path.mkdir(parents=True, exist_ok=True)
        opts.cwd = opts.cwd or self.cwd
        claude_config_dir = self.session_path
        opts.env.setdefault("CLAUDE_CONFIG_DIR", str(claude_config_dir))
        if sdk_tools:
            if not isinstance(opts.mcp_servers, dict):
                raise ValueError("job_tools require mcp_servers to be a mapping so the ReMe SDK server can be merged")
            opts.mcp_servers = dict(opts.mcp_servers)
            if self.MCP_SERVER_NAME in opts.mcp_servers:
                raise ValueError(f"mcp_servers already contains reserved server name {self.MCP_SERVER_NAME!r}")
            opts.mcp_servers[self.MCP_SERVER_NAME] = create_sdk_mcp_server(
                name=self.MCP_SERVER_NAME,
                tools=sdk_tools,
            )
            opts.allowed_tools = list(opts.allowed_tools)
            opts.allowed_tools.extend(f"mcp__{self.MCP_SERVER_NAME}__{tool.name}" for tool in sdk_tools)

        if (output_schema := kwargs.get("output_schema")) is not None:
            opts.output_format = {"type": "json_schema", "schema": output_schema}

        return opts

    # ----- reply / reply_stream --------------------------------------------

    async def _session_options(self, kwargs):
        options = await super()._session_options(kwargs)
        if options.get("continue_conversation"):
            sdk = self._build_options("", **options)
            if sdk.session_id and not sdk.fork_session:
                raise ValueError("session_id cannot be used with continue_conversation unless fork_session=True")
            async with asyncio.timeout(sdk.load_timeout_ms / 1000):
                options["resume"] = sdk.resume or await self._sessions.latest(
                    self._sessions.location(sdk), sdk.session_store
                )
            options["continue_conversation"] = False
        return options

    async def _reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Keep one session lease through SDK shutdown and metadata publication."""
        options = self._build_options(inputs, stream=True, **kwargs)
        session_id = self._target(options)
        options.env["CLAUDE_CODE_BG_TASKS_REPORT_RUNNING"] = "1"
        turn_id = str(uuid4())
        async with self._sessions.lease(session_id):
            data = await self._location(options)
            if options.session_id and await self._sessions.exists(session_id, data, options.session_store):
                raise FileExistsError(f"Claude session already exists: {session_id}")
            await self._sessions.save(session_id, data)
            async with aclosing(self._stream_reply(inputs, options, turn_id)) as stream:
                async for chunk in stream:
                    if chunk.chunk_type == ChunkEnum.REPLY_END:
                        terminal = chunk
                    else:
                        yield chunk
        yield terminal

    async def _stream_reply(self, inputs: str, opts: Any, turn_id: str) -> AsyncGenerator[StreamChunk, None]:
        """Stream one invocation, keeping model-message boundaries inside it."""
        from claude_agent_sdk import (
            AssistantMessage,
            MirrorErrorMessage,
            RateLimitEvent,
            ResultMessage,
            StreamEvent,
            SystemMessage,
            UserMessage,
            query,
        )

        block_states: dict[str | None, dict[int, events.BlockState]] = {}
        visible_tool_call_ids: set[str] = set()
        partial_message_ids: dict[str | None, str] = {}
        current_session_id = None
        emitted_content = False
        started = False
        result: AgentReply | None = None
        usage = None
        expected_trailing_error = None

        async def prompt():
            yield {
                "type": "user",
                "uuid": turn_id,
                "parent_tool_use_id": None,
                "message": {"role": "user", "content": inputs},
            }

        try:
            async with aclosing(query(prompt=prompt(), options=opts)) as stream:
                async for msg in stream:
                    current_session_id = getattr(msg, "session_id", None) or current_session_id
                    if not started:
                        started = True
                        yield self._chunk(
                            ChunkEnum.REPLY_START,
                            event="start",
                            turn_id=turn_id,
                            session_id=current_session_id,
                            status="running",
                        )
                    if expected_trailing_error is not None and not (
                        isinstance(msg, SystemMessage) and msg.subtype == "session_state_changed"
                    ):
                        expected_trailing_error = None
                    chunks = []
                    parent_id = getattr(msg, "parent_tool_use_id", None)
                    if isinstance(msg, StreamEvent):
                        if msg.event.get("type") == "message_start":
                            partial_message_ids[parent_id] = msg.event.get("message", {}).get("id") or msg.uuid
                        chunk = events.raw_event_to_chunk(
                            msg.event,
                            session_id=current_session_id,
                            block_states=block_states.setdefault(parent_id, {}),
                            message_id=partial_message_ids.get(parent_id),
                        )
                        chunk.metadata["parent_tool_use_id"] = msg.parent_tool_use_id
                        if chunk.chunk_type == ChunkEnum.TOOL_CALL and chunk.tool_call_id:
                            visible_tool_call_ids.add(chunk.tool_call_id)
                        chunks.append(chunk)
                    elif isinstance(msg, (AssistantMessage, UserMessage)):
                        message_id = (
                            getattr(msg, "message_id", None)
                            or partial_message_ids.get(parent_id)
                            or getattr(msg, "uuid", None)
                            or uuid4().hex
                        )
                        chunks = events.message_content_to_chunks(
                            msg,
                            current_session_id,
                            visible_tool_call_ids,
                            include_text=isinstance(msg, AssistantMessage),
                            message_id=message_id,
                        )
                        if isinstance(msg, AssistantMessage):
                            partial_message_ids.pop(parent_id, None)
                    elif isinstance(msg, ResultMessage):
                        if msg.is_error:
                            expected_trailing_error = (
                                f"Claude Code returned an error result: {events.result_error_text(msg)}"
                            )
                        if not emitted_content and msg.result:
                            chunks.append(
                                self._chunk(
                                    ChunkEnum.CONTENT,
                                    event="end",
                                    block_id=f"{turn_id}:result",
                                    chunk=msg.result,
                                ),
                            )
                        chunks.extend(events.result_message_to_chunks(msg))
                        status = "completed"
                        if msg.terminal_reason in {"aborted_streaming", "aborted_tools"}:
                            status = "interrupted"
                        elif msg.is_error or msg.subtype != "success":
                            status = "failed"
                        elif msg.deferred_tool_use is not None:
                            status = "waiting"
                        usage = events.usage_from_message(msg.usage) if msg.usage is not None else None
                        result = self._reply_result(
                            session_id=msg.session_id or "",
                            result=msg.result,
                            structured_output=msg.structured_output,
                            usage=usage,
                            status=status,
                            error=events.result_error_text(msg) if status == "failed" else None,
                            raw=self._serialize(msg),
                        )
                    elif isinstance(msg, MirrorErrorMessage):
                        chunks.append(
                            self._chunk(
                                ChunkEnum.DATA,
                                event="end",
                                chunk=f"Session mirror failed: {msg.error}",
                                metadata={"event": "session_mirror_error", "session_key": msg.key},
                            ),
                        )
                    elif isinstance(msg, RateLimitEvent):
                        if msg.rate_limit_info.status == "rejected":
                            chunks.append(self._chunk(ChunkEnum.ERROR, chunk="Rate limit exceeded"))
                    else:
                        chunks.append(
                            self._chunk(
                                ChunkEnum.DATA,
                                event="end",
                                chunk=self._serialize(msg),
                                metadata={"visibility": "diagnostic"},
                            ),
                        )
                    if not chunks:
                        chunks = [self._chunk(ChunkEnum.DATA, chunk=None, metadata={"visibility": "diagnostic"})]
                    for chunk in chunks:
                        chunk.metadata.pop("native", None)
                    chunks[0].metadata["native"] = self._serialize(msg)
                    for chunk in chunks:
                        chunk.metadata["parent_tool_use_id"] = parent_id
                        chunk.turn_id = turn_id
                        chunk.session_id = chunk.session_id or current_session_id
                        if chunk.chunk_type == ChunkEnum.CONTENT and chunk.chunk:
                            emitted_content = True
                        yield chunk
        except Exception as exc:
            if expected_trailing_error is None or str(exc) != expected_trailing_error:
                raise
            self.logger.debug(f"Ignoring Claude Code process exit after error result: {exc}")
        finally:
            if usage is not None:
                self._record_token_usage(usage)
        if result is None:
            raise RuntimeError("Claude Code result message not received")
        yield self._chunk(
            ChunkEnum.REPLY_END,
            event="end",
            session_id=result["session_id"],
            turn_id=turn_id,
            status=result["status"],
            chunk={key: value for key, value in result.items() if key != "events"},
            metadata={"error": result["error"]},
        )
