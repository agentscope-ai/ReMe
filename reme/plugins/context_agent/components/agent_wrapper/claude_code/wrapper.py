"""Claude Code SDK backend for the unified agent wrapper."""

import asyncio
import os
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from copy import deepcopy
from dataclasses import fields
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import Field, field_validator

from reme.app import Ref, register
from reme.app.utils.concurrency import finish_cleanup
from reme.core.constants import REME_IPV4_LOOPBACK_HOST
from reme.core.job_scope import tool_content
from reme.plugins.context_agent.runtime.tools import (
    agent_tool_definition,
    agent_tools,
    invoke_tool,
)
from reme.plugins.context_agent.schema.agent_reply import AgentOutcome
from reme.plugins.context_agent.schema.chunk_enum import ChunkEnum
from reme.plugins.context_agent.schema.stream_chunk import StreamChunk

from ...anthropic_relay import BaseAnthropicRelay
from ..base import BaseAgentWrapper, WrapperSettings
from . import events
from .sessions import CcSessions, SessionData

if TYPE_CHECKING:
    from claude_agent_sdk import ClaudeAgentOptions

    from reme.app.jobs import BaseJob


class ClaudeSettings(WrapperSettings):
    """Validate the selected SDK before committing a worker replacement."""

    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    sandbox_network_access: bool = False
    env: dict[str, str] = Field(default_factory=dict)
    session_id: str | None = None
    continue_conversation: bool = False
    tools: list[str] | dict | None = None
    allowed_tools: list[str] = Field(default_factory=list)
    disallowed_tools: list[str] = Field(default_factory=list)
    permission_mode: str | None = None
    extra_args: dict = Field(default_factory=dict)
    mcp_servers: Any = None
    session_store: Any = None
    sdk_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("sdk_options")
    @classmethod
    def check_sdk(cls, value):
        allowed = CcAgentWrapper._sdk_options() - cls.model_fields.keys()
        if invalid := value.keys() - allowed:
            raise ValueError(f"Unsupported Claude SDK fields: {sorted(invalid)}")
        return value

    def options(self):
        options = super().options()
        return {**options.pop("sdk_options", {}), **options}

    @field_validator("effort")
    @classmethod
    def validate_effort(cls, value):
        from typing import get_args

        from claude_agent_sdk.types import EffortLevel

        if value is not None and value not in get_args(EffortLevel):
            raise ValueError("Unknown Claude reasoning effort")
        return value


@register("claude_code")
class CcAgentWrapper(BaseAgentWrapper):
    """Agent wrapper backed by Claude Code SDK."""

    SDK_PACKAGE = "claude-agent-sdk"
    MCP_SERVER_NAME = "reme"
    _CALL_OPTIONS = BaseAgentWrapper._CALL_OPTIONS | {"session_id", "model", "continue_conversation"}

    @staticmethod
    def _sdk_options():
        from claude_agent_sdk import ClaudeAgentOptions

        wrapper_fields = {"cwd", "system_prompt", "skills", "output_format"}
        return {field.name for field in fields(ClaudeAgentOptions)} - wrapper_fields

    settings_model = ClaudeSettings
    anthropic_relay = Ref(BaseAnthropicRelay, optional=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.anthropic_relay = None
        self._warned_relay = False

    @property
    def session_path(self):
        return self.agent_root / ".claude"

    @cached_property
    def _sessions(self):
        return self._session_store()

    def _session_store(self) -> CcSessions:
        """Share writer locks for the same metadata directory across wrapper replacements."""
        root = (self.session_path / "claude_sessions").resolve()
        stores = self.app.metadata.setdefault("__claude_session_owners", {}) if self.app else {}
        if root not in stores:
            stores[root] = CcSessions(root, self.paths.workspace)
        return stores[root]

    def _session_defaults(self, env: dict[str, str] | None = None) -> SessionData:
        """Resolve the same location for SDK calls and standalone session lookups."""
        if env is None:
            env = {**(self.kwargs.get("env") or {}), **self.subprocess_environment}
        cwd = self.cwd.resolve()
        config_dir = Path(env.get("CLAUDE_CONFIG_DIR") or self.session_path).expanduser()
        return SessionData(cwd=str(cwd), config_dir=str((cwd / config_dir).resolve()))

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
                        usage = events.usage_from_message(message.usage)
                        if message.num_turns or (usage is not None and usage.total_tokens):
                            raise RuntimeError("Claude session creation unexpectedly invoked a model")
                        return
            raise RuntimeError("Claude session creation receipt not received")

    async def _create_session(self, **kwargs) -> str:
        """Create or CLI-fork without inference, including a source's queued current input.

        The Python SDK's file-copy fork sees only committed transcript records;
        CLI --resume --fork-session also restores the running source's input queue.
        Neither path clones a tool process or interrupts the source execution.
        """
        kwargs.update(job_tools=[], native_tools=False, output_schema=None)
        options = self._build_options(**kwargs)
        session_id = await self._target(options)
        if session_id == options.resume:
            if not await self._session_exists(session_id):
                raise FileNotFoundError(f"Claude session not found: {session_id}")
            return session_id
        async with self._open_session(session_id, options) as data:
            await finish_cleanup(self._seed_session(options))
            if not await self._sessions.entries(session_id, data, options.session_store):
                raise RuntimeError("Claude empty session was not persisted")
        return session_id

    async def _target(self, options: "ClaudeAgentOptions") -> str:
        """Resolve the session once so the writer lock and the SDK use the same target."""
        if options.continue_conversation:
            if options.session_id and not options.fork_session:
                raise ValueError("session_id cannot be used with continue_conversation unless fork_session=True")
            if not options.resume:
                async with asyncio.timeout(options.load_timeout_ms / 1000):
                    options.resume = await self._sessions.latest(
                        self._session_defaults(options.env), options.session_store
                    )
            options.continue_conversation = False

        options.resume, target = self._sessions.resolve(
            resume=options.resume, session_id=options.session_id, fork_session=options.fork_session
        )
        options.session_id = None if target == options.resume else target
        options.env["CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS"] = "1"
        return target

    @asynccontextmanager
    async def _open_session(self, session_id: str, options: "ClaudeAgentOptions") -> AsyncIterator[SessionData]:
        """Hold the writer lock from the conflict check through SDK shutdown."""
        async with self._sessions.lease(session_id):
            data = await self._location(options)
            if options.session_id and await self._sessions.exists(session_id, data, options.session_store):
                raise FileExistsError(f"Claude session already exists: {session_id}")
            if agent_tools.get() is None:
                await self._sessions.save(session_id, data)
            yield data

    async def _location(self, options: "ClaudeAgentOptions") -> SessionData:
        data = self._session_defaults(options.env)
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

        from reme.core.services.images import image_content

        async def run_job(args):
            response = await invoke_tool(job, dict(args), injected, names)
            text, previews = tool_content(response, "image" if job.full_name == "file-system.view_image" else "auto")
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

    def _build_options(self, *, stream: bool = False, **kwargs) -> "ClaudeAgentOptions":
        """Build SDK options for session management or a streaming reply."""
        from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server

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
                extra_args={"no-session-persistence": None},
                session_store=None,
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
        opts = ClaudeAgentOptions(cwd=self.cwd, **option_kwargs)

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
        opts.env.setdefault("CLAUDE_CONFIG_DIR", str(self.session_path))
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

    async def _reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Close the SDK stream and release the session before publishing the outcome."""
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

        if not isinstance(inputs, str):
            raise NotImplementedError("Only string input is supported for Claude Code.")

        options = self._build_options(stream=True, **kwargs)
        session_id = await self._target(options)
        options.env["CLAUDE_CODE_BG_TASKS_REPORT_RUNNING"] = "1"
        turn_id = str(uuid4())
        block_states: dict[str | None, dict[int, events.BlockState]] = {}
        visible_tool_call_ids: set[str] = set()
        partial_message_ids: dict[str | None, str] = {}
        emitted_content = False
        started = False
        result: AgentOutcome | None = None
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
            async with (
                self._open_session(session_id, options),
                aclosing(query(prompt=prompt(), options=options)) as stream,
            ):
                async for msg in stream:
                    if not started:
                        started = True
                        yield StreamChunk(
                            chunk_type=ChunkEnum.REPLY_START,
                            event="start",
                            turn_id=turn_id,
                            session_id=session_id,
                            status="running",
                        )
                    if expected_trailing_error is not None and not (
                        isinstance(msg, SystemMessage) and msg.subtype == "session_state_changed"
                    ):
                        expected_trailing_error = None
                    native = self._serialize(msg)
                    chunks = []
                    parent_id = getattr(msg, "parent_tool_use_id", None)
                    if isinstance(msg, StreamEvent):
                        if msg.event.get("type") == "message_start":
                            partial_message_ids[parent_id] = msg.event.get("message", {}).get("id") or msg.uuid
                        chunk = events.raw_event_to_chunk(
                            msg.event,
                            block_states=block_states.setdefault(parent_id, {}),
                            message_id=partial_message_ids.get(parent_id),
                        )
                        if chunk.chunk_type == ChunkEnum.TOOL_CALL and chunk.tool_call_id:
                            visible_tool_call_ids.add(chunk.tool_call_id)
                        chunks.append(chunk)
                    elif isinstance(msg, (AssistantMessage, UserMessage)):
                        message_id = (
                            getattr(msg, "message_id", None)
                            or partial_message_ids.get(parent_id)
                            or msg.uuid
                            or uuid4().hex
                        )
                        chunks = events.message_content_to_chunks(
                            msg,
                            visible_tool_call_ids=visible_tool_call_ids,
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
                                StreamChunk(
                                    chunk_type=ChunkEnum.CONTENT,
                                    event="end",
                                    block_id=f"{turn_id}:result",
                                    chunk=msg.result,
                                ),
                            )
                        usage = events.usage_from_message(msg.usage)
                        chunks.extend(events.result_message_to_chunks(msg, usage))
                        status = "completed"
                        if msg.terminal_reason in {"aborted_streaming", "aborted_tools"}:
                            status = "interrupted"
                        elif msg.is_error or msg.subtype != "success":
                            status = "failed"
                        elif msg.deferred_tool_use is not None:
                            status = "waiting"
                        result = self._reply_result(
                            session_id=session_id,
                            result=msg.result,
                            structured_output=msg.structured_output,
                            usage=usage,
                            status=status,
                            error=events.result_error_text(msg) if status == "failed" else None,
                            # A stream consumer may edit the event before reply_end is emitted.
                            raw=deepcopy(native),
                        )
                    elif isinstance(msg, MirrorErrorMessage):
                        chunks.append(
                            StreamChunk(
                                chunk_type=ChunkEnum.DATA,
                                event="end",
                                chunk=f"Session mirror failed: {msg.error}",
                                metadata={"event": "session_mirror_error", "session_key": msg.key},
                            ),
                        )
                    elif isinstance(msg, RateLimitEvent):
                        if msg.rate_limit_info.status == "rejected":
                            chunks.append(StreamChunk(chunk_type=ChunkEnum.ERROR, chunk="Rate limit exceeded"))
                    else:
                        chunks.append(
                            StreamChunk(
                                chunk_type=ChunkEnum.DATA,
                                event="end",
                                chunk=native,
                                metadata={"visibility": "diagnostic"},
                            ),
                        )
                    self._attach_native(chunks, native, session_id=session_id, turn_id=turn_id)
                    for chunk in chunks:
                        chunk.metadata["parent_tool_use_id"] = parent_id
                        chunk.turn_id = turn_id
                        chunk.session_id = session_id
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
        yield self._reply_end(result, turn_id)
