"""Base agent wrapper component."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from functools import cached_property
from importlib import metadata
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator

from reme.app import Settings
from reme.core.component import BaseComponent
from reme.core.constants import FILE_TRANSFER_JOBS
from reme.core.prompt import PromptHandler
from reme.core.schema.file_path import PathRestrictions
from reme.plugins.context_agent.schema.agent_reply import (
    AgentOutcome,
    AgentReply,
    AgentReplyStatus,
    collect_reply,
)
from reme.plugins.context_agent.schema.chunk_enum import ChunkEnum
from reme.plugins.context_agent.schema.stream_chunk import StreamChunk
from reme.plugins.context_agent.schema.token_usage import TokenUsage
from reme.plugins.file_system.transfer.client import TransferTool, transfer_directory

from ...runtime.environment import agent_environment
from ...runtime.tools import agent_tools, configured_job_arguments


class WrapperSettings(Settings):
    cwd: str | Path | None = None
    base_system_prompt: str | None = None
    native_tools: bool = Field(default=False, strict=True)
    transfer_dir: str | Path | None = None
    job_tools: list[str] = Field(default_factory=list)
    sandbox: str | dict | None = None
    resume: str | bool | None = None
    fork_session: bool = False
    effort: str | None = None
    output_schema: Any = None
    injected_job_kwargs: dict | None = None

    @field_validator("injected_job_kwargs")
    @classmethod
    def check_arguments(cls, value):
        return configured_job_arguments(value)

    def options(self):
        return self.model_dump(
            by_alias=True, exclude_unset=True, exclude={"cwd", "base_system_prompt", "native_tools", "transfer_dir"}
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

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.kwargs = self.settings.options()
        self.native_tools = self.settings.native_tools
        self.transfer_dir = transfer_directory(self.settings.transfer_dir) if self.settings.transfer_dir else None

    @property
    def cwd(self):
        return self.paths.workspace / (self.settings.cwd or ".")

    @cached_property
    def prompt(self):
        return PromptHandler.for_class(type(self), self.app.settings.language if self.app else "")

    @property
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
    def system_prompt(self) -> str:
        """Resolve the role and skills locally so concurrent batches can share a wrapper."""
        scope = agent_tools.get()
        run = scope.active if scope else None
        if run is None:
            return self.base_system_prompt
        if not run.skills:
            return scope.system_prompt
        entries = [
            f"- name: {skill.name}\n  description: {skill.description}\n  path: {skill.path}" for skill in run.skills
        ]
        intro = self.prompt.get_prompt("skill_instructions")
        return "\n\n".join(filter(None, (scope.system_prompt, intro, *entries)))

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

    def _bound_tools(self, options):
        """Bind only the selected Jobs. Local disk grants belong to File System transfers."""
        job_tools = options.get("job_tools", [])
        if not isinstance(job_tools, list) or not all(isinstance(n, str) for n in job_tools):
            raise ValueError("job_tools must be a list of job names")
        if not job_tools:
            return []
        if self.app is None:
            raise RuntimeError("Cannot resolve job_tools without an application")
        manager = self.app.job_manager
        selected = []
        for name in dict.fromkeys(manager.aliases.get(key, key) for key in job_tools):
            if name not in manager.jobs:
                raise KeyError(f"Job '{name}' not found")
            job = manager.jobs[name]
            if not job.config.enabled:
                continue
            if action := FILE_TRANSFER_JOBS.get(job.full_name):
                if self.transfer_dir is None or action == "download" and options.get("sandbox") == "read-only":
                    raise ValueError(f"Transfer tool unavailable: {name}")
                job = TransferTool(job, self.transfer_dir)
            selected.append(job)
        return selected

    @staticmethod
    def _attach_native(chunks: list[StreamChunk], native: dict, *, session_id: str, turn_id: str) -> None:
        """Keep one copy of a provider event even when it has no display blocks."""
        if not chunks:
            chunks.append(
                StreamChunk(
                    chunk_type=ChunkEnum.DATA,
                    chunk=None,
                    session_id=session_id,
                    turn_id=turn_id,
                    metadata={"visibility": "diagnostic"},
                ),
            )
        chunks[0].metadata["native"] = native

    def _record_token_usage(self, usage: TokenUsage) -> None:
        """Add one completed invocation to the application token tree."""
        if self.app is None:
            return
        counters = self.app.metadata
        with counters.setdefault("agent.usage.lock", Lock()):
            total = counters.setdefault("agent.usage", {}).setdefault(self.name, {})
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                total[key] = total.get(key, 0) + getattr(usage, key)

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
    def _reply_end(outcome: AgentOutcome, turn_id: str, **kwargs: Any) -> StreamChunk:
        """Build the terminal event from the final outcome after session cleanup."""
        return StreamChunk(
            chunk_type=ChunkEnum.REPLY_END,
            event="end",
            session_id=outcome["session_id"],
            turn_id=turn_id,
            status=outcome["status"],
            chunk=outcome,
            **kwargs,
        )

    async def reply(self, inputs: Any, **kwargs) -> AgentReply:
        """Collect the same execution used by streaming; errors and cancellation propagate."""
        return await collect_reply(self.reply_stream(inputs, **kwargs))

    async def create_session(self, **kwargs) -> str:
        """Create an empty native session using the current wrapper and call options."""
        options = self._session_options(kwargs)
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
        options = {"job_tools": [], "native_tools": self.native_tools, **self.kwargs, **kwargs}
        if scope := agent_tools.get():
            if options.get("resume") or options.get("continue_conversation") or options.get("session_id"):
                raise ValueError("Context Agent batches require a new session")
            options.update(job_tools=scope.job_tools, native_tools=False)
        if "output_schema" in options:
            options["output_schema"] = self._normalize_output_schema(options["output_schema"])
        defaults = self.kwargs.get("injected_job_kwargs") or {}
        if defaults and "injected_job_kwargs" in kwargs:
            injected = kwargs["injected_job_kwargs"] or {}
            grants = {**defaults, **injected}
            if "_allowed_paths" in defaults:
                grants["_allowed_paths"] = PathRestrictions.combine(
                    defaults["_allowed_paths"], injected.get("_allowed_paths")
                )
            options["injected_job_kwargs"] = grants
        return options

    async def reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Stream one invocation with its current tools."""
        options = self._session_options(kwargs)
        async with aclosing(self._reply_stream(inputs, **options)) as stream:
            async for chunk in stream:
                yield chunk

    async def _reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Implement one backend execution."""
        raise NotImplementedError
        yield  # pylint: disable=unreachable
