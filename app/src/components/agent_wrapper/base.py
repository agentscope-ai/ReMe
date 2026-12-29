"""Base agent wrapper component."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import ExitStack, aclosing, contextmanager
from copy import deepcopy
from functools import cached_property
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator

from ...core.access import check_application
from ...core.agent_environment import agent_environment
from ...core.agent_tools import BoundTool, configured_job_arguments, resolve_job_tools
from ...schema.agent import AgentChunk, AgentOutcome, AgentReply, AgentReplyStatus, ChunkEnum, TokenUsage, collect_reply
from ...schema.config import Settings
from ...utils.prompt import PromptHandler
from ..base import BaseComponent

SESSION_RESUME_OPTIONS = ("resume", "continue_conversation", "session_id", "fork_session")


class WrapperSettings(Settings):
    cwd: str | Path | None = None
    base_system_prompt: str | None = None
    isolated: bool = Field(default=False, strict=True)
    native_tools: bool = Field(default=False, strict=True)
    job_tools: list[str] = Field(default_factory=list)
    resume: str | bool | None = None
    fork_session: bool = False
    effort: str | None = None
    output_schema: Any = None
    injected_job_kwargs: dict | None = None

    @field_validator("injected_job_kwargs")
    @classmethod
    def check_arguments(cls, value):
        return configured_job_arguments(value)

    def validate_jobs(self, jobs, path) -> None:
        resolve_job_tools(self.job_tools, jobs, path)

    def options(self):
        return self.model_dump(
            by_alias=True,
            exclude_unset=True,
            exclude={"cwd", "base_system_prompt", "native_tools", "job_tools", "isolated", "injected_job_kwargs"},
        )


class BaseAgentWrapper(BaseComponent):
    """Bind the role and tools once. Each SDK owns its native session state."""

    component_type = "agent_wrapper"
    SDK_PACKAGE: ClassVar[str | None] = None

    # Stable prompts and tool definitions favor KV cache reuse across turns.
    # Keep them on the wrapper, not in call arguments. A configuration change
    # may invalidate the cache. Each SDK owns its session persistence.
    _CALL_OPTIONS = frozenset({"resume", "fork_session", "effort", "output_schema", "injected_job_kwargs"})
    settings_model = WrapperSettings

    def _init(self) -> None:
        self.kwargs = self.settings.options()
        self.native_tools = self.settings.native_tools and not self.settings.isolated
        self.job_tools = tuple(self.settings.job_tools)

    @property
    def cwd(self):
        return self.paths.workspace / (self.settings.cwd or ".")

    @cached_property
    def prompt(self):
        return PromptHandler.for_class(type(self), self.app.config.language if self.app else "")

    @cached_property
    def base_system_prompt(self):
        if self.settings.base_system_prompt is not None:
            return self.settings.base_system_prompt
        return self.prompt.get_prompt("base_system_prompt")

    async def _start(self) -> None:
        """Report the SDK once the application's logging settings are active."""
        if self.SDK_PACKAGE:
            try:
                sdk_version = metadata.version(self.SDK_PACKAGE)
            except metadata.PackageNotFoundError:
                sdk_version = "unknown"
            self.logger.info(f"Agent SDK name={self.name} package={self.SDK_PACKAGE} version={sdk_version}")

    @property
    def subprocess_environment(self) -> dict[str, str]:
        """Configured environment variables for child agent processes."""
        return agent_environment(self.app)

    @staticmethod
    def _normalize_output_schema(schema: Any) -> dict | None:
        """Return a JSON-serializable output schema shared by every backend."""
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            return schema.model_json_schema()
        if schema is None or isinstance(schema, dict):
            return schema
        raise TypeError("output_schema must be a JSON schema dict or BaseModel class")

    def _bind_tools(self, arguments: dict, expired: asyncio.Event) -> tuple[BoundTool, ...]:
        """Snapshot the caller and arguments once per turn, before entering any SDK."""
        if not self.job_tools:
            return ()
        if self.app is None:
            raise RuntimeError("Cannot resolve job_tools without an application")
        manager = self.app.job_manager
        names = resolve_job_tools(self.job_tools, manager.jobs, f"agent_wrapper.{self.name}")
        caller = self.app._caller()
        fixed = deepcopy({**(self.settings.injected_job_kwargs or {}), **arguments})
        selected = []
        for name in names:
            job = manager.jobs[name]
            if not job.config.enabled:
                continue
            tool = BoundTool(
                job=job,
                wrapper=self,
                caller=caller,
                description=job.description,
                parameters=job.schema(caller=caller),
                _fixed=fixed,
                _expired=expired,
            )
            selected.append(self.app.bind_agent_tool(tool))
        return tuple(selected)

    @staticmethod
    def _attach_native(chunks: list[AgentChunk], native: dict, *, session_id: str, turn_id: str) -> None:
        """Keep one copy of a provider event even when it has no display blocks."""
        if not chunks:
            chunks.append(
                AgentChunk(
                    chunk_type=ChunkEnum.DATA,
                    chunk=None,
                    session_id=session_id,
                    turn_id=turn_id,
                    metadata={"visibility": "diagnostic"},
                ),
            )
        chunks[0].metadata["native"] = native

    @staticmethod
    def _serialize(value: Any) -> Any:
        """Keep native model/dataclass fields in a JSON-serializable form."""
        from pydantic_core import to_jsonable_python

        return to_jsonable_python(value, by_alias=True)

    @staticmethod
    def _reply_result(
        *,
        session_id: str,
        result: str | None,
        raw: dict[str, Any],
        status: AgentReplyStatus = "completed",
        error: str | None = None,
        structured_output: Any = None,
        usage: TokenUsage | None = None,
    ) -> AgentOutcome:
        """Build the same portable fields for every backend."""
        return AgentOutcome(
            session_id=session_id,
            result=result or "",
            structured_output=structured_output,
            usage=usage.model_dump() if usage is not None else None,
            status=status,
            error=error,
            raw=raw,
        )

    @staticmethod
    def _reply_end(outcome: AgentOutcome, turn_id: str, **kwargs: Any) -> AgentChunk:
        """Build the terminal event from the final outcome after session cleanup."""
        return AgentChunk.model_validate(
            dict(
                chunk_type=ChunkEnum.REPLY_END,
                event="end",
                session_id=outcome["session_id"],
                turn_id=turn_id,
                status=outcome["status"],
                chunk=outcome,
                **kwargs,
            )
        )

    async def reply(self, inputs: Any, **kwargs) -> AgentReply:
        """Collect the same execution used by streaming; errors and cancellation propagate."""
        return await collect_reply(self.reply_stream(inputs, **kwargs))

    async def create_session(self, **kwargs) -> str:
        """Create an empty native session using the current wrapper and call options."""
        with self._invocation(kwargs) as options:
            return await self._create_session(**options)

    async def _create_session(self, **kwargs) -> str:
        raise NotImplementedError(f"{type(self).__name__} does not support session creation")

    async def get_session_path(self, session_id: str) -> Path | None:
        """Return the native session file path, or None when no path is available.

        The returned path may precede file creation. Lookup errors propagate.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support session path lookup")

    def _session_options(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Keep prompt and tool configuration out of per-turn overrides."""
        if invalid := kwargs.keys() - self._CALL_OPTIONS:
            raise TypeError(f"Configure on agent_wrapper, not per call: {', '.join(sorted(invalid))}")
        options = {**self.kwargs, **kwargs}
        options.update(
            system_prompt=self.base_system_prompt, native_tools=self.native_tools, isolated=self.settings.isolated
        )
        if self.settings.isolated and any(options.get(key) for key in SESSION_RESUME_OPTIONS):
            raise ValueError("Isolated agent calls require a new session")
        if "output_schema" in options:
            options["output_schema"] = self._normalize_output_schema(options["output_schema"])
        return options

    @contextmanager
    def _invocation(self, kwargs):
        """Bind per-call permissions to this wrapper's fixed role and tools."""
        check_application(self.app)
        options = self._session_options(kwargs)
        arguments = configured_job_arguments(options.pop("injected_job_kwargs", None))
        expired = asyncio.Event()
        try:
            options["bound_tools"] = self._bind_tools(arguments, expired)
            yield options
        finally:
            expired.set()

    async def reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[AgentChunk, None]:
        """Stream the reply and end tool access before exposing the terminal event."""
        with ExitStack() as grants:
            options = grants.enter_context(self._invocation(kwargs))
            async with aclosing(self._reply_stream(inputs, **options)) as stream:
                async for chunk in stream:
                    if chunk.chunk_type == ChunkEnum.REPLY_END:
                        grants.close()
                    yield chunk

    async def _reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[AgentChunk, None]:
        """Implement one backend execution."""
        raise NotImplementedError
        yield  # pylint: disable=unreachable
