"""Base agent wrapper component."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from importlib import metadata
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar

from pydantic import BaseModel

from reme.constants import FILE_TRANSFER_JOBS
from reme.core.component import BaseComponent
from reme.enumeration import ChunkEnum, ComponentEnum
from reme.plugins.file_system.client.transfer import TransferTool, transfer_directory
from reme.schema.agent_reply import AgentOutcome, AgentReply, AgentReplyStatus, collect_reply
from reme.schema.file_path import PathRestrictions
from reme.schema.stream_chunk import StreamChunk
from reme.schema.token_usage import TokenUsage
from reme.utils.prompt import PromptHandler

from ..environment import agent_environment
from ..tools import agent_tools, configured_job_arguments


class BaseAgentWrapper(BaseComponent):
    """Bind the role and tools once. Each SDK owns its native session state."""

    component_type = ComponentEnum.AGENT_WRAPPER
    SDK_PACKAGE: ClassVar[str | None] = None

    # Stable prompts and tool definitions favor KV cache reuse across turns.
    # Keep them on the wrapper, not in call arguments. A configuration change
    # may invalidate the cache. Each SDK owns its session persistence.
    _CALL_OPTIONS = frozenset({"resume", "fork_session", "effort", "output_schema", "injected_job_kwargs"})
    _CONFIG_OPTIONS = frozenset({"job_tools", "sandbox"})

    @classmethod
    def config_options(cls):
        return cls._CALL_OPTIONS | cls._CONFIG_OPTIONS

    def __init__(
        self,
        cwd: str | Path | None = None,
        base_system_prompt: str | None = None,
        native_tools: bool = False,
        transfer_dir: str | Path | None = None,
        *,
        name=None,
        backend="",
        app_context=None,
        **kwargs,
    ) -> None:
        """Override the localized base prompt and choose the wrapper's tools."""
        if base_system_prompt is not None and not isinstance(base_system_prompt, str):
            raise TypeError("base_system_prompt must be a string")
        if not isinstance(native_tools, bool):
            raise ValueError("native_tools must be a boolean")
        super().__init__(name=name, backend=backend, app_context=app_context)
        self.kwargs = kwargs
        if invalid := self.kwargs.keys() - self.config_options():
            raise TypeError(f"Unsupported agent_wrapper options: {', '.join(sorted(invalid))}")
        if "injected_job_kwargs" in kwargs:
            self.kwargs["injected_job_kwargs"] = configured_job_arguments(kwargs["injected_job_kwargs"])
        self.native_tools = native_tools
        self.transfer_dir = transfer_directory(transfer_dir) if transfer_dir else None
        self.cwd = self.workspace_path / (cwd or ".")
        language = self.app.settings.language if self.app else ""
        self.prompt = PromptHandler.for_class(type(self), language)
        self.base_system_prompt = (
            self.prompt.get_prompt("base_system_prompt") if base_system_prompt is None else base_system_prompt
        )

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
