"""Base agent wrapper component."""

from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from datetime import datetime
from importlib import metadata
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel

from ....constants import FILE_TRANSFER_JOBS
from ....core.component import BaseComponent
from ....core.job_scope import private_job, visible_jobs
from ....enumeration import ChunkEnum, ComponentEnum
from ....schema import (
    AgentReply,
    SessionMessage,
    SessionSnapshot,
    SessionStatus,
    StreamChunk,
    TokenUsage,
)
from ....schema.agent_reply import AgentReplyStatus, collect_reply
from ....schema.file_path import PathRestrictions
from ....utils.prompt import PromptHandler
from ....utils.timezone import resolve_timezone
from ...client.transfer import TransferTool, transfer_directory

if TYPE_CHECKING:
    from ....jobs import BaseJob


class BaseAgentWrapper(BaseComponent):
    """One session contract for Codex, Claude Code and AgentScope.

    Every backend forks current context independently, including during a turn.
    Immediate append submits without the generation lock; idle append waits.
    Both return only after durable persistence, with the same retry identity.

    Codex owns its native active-input queue. Claude uses the invocation's live
    SDK client, since another resumed CLI cannot update its in-memory context.
    Claude's no-query batches are serialized to prevent queued user frames
    being merged into another message's durable ID.
    AgentScope queues observations until model-input/reply boundaries, because
    concurrent observe() during SDK compression can be overwritten.

    Native ephemeral threads are a Codex feature: they inherit model context,
    but cannot expose hydrated turns or provide durable append receipts.
    Claude/AgentScope forks remain file-backed; releasing runtime resources
    never deletes history.
    The shared read-only hint restricts builtins in Claude/AgentScope; it is
    not their OS command sandbox. Native tool/network settings remain specific
    to each SDK.
    """

    component_type = ComponentEnum.AGENT_WRAPPER
    SDK_PACKAGE: ClassVar[str | None] = None

    def __init__(
        self,
        cwd: str | Path | None = None,
        project_path: str | Path | None = None,
        native_tools: bool = False,
        transfer_dir: str | Path | None = None,
        **kwargs,
    ) -> None:
        """Set the default tools for this wrapper. Each call can override them."""
        if not isinstance(native_tools, bool):
            raise ValueError("native_tools must be a boolean")
        super().__init__(**kwargs)
        self.native_tools = native_tools
        self.transfer_dir = transfer_directory(transfer_dir) if transfer_dir else None
        self._cwd = cwd
        self._project_path = project_path
        language = self.app_context.app_config.language if self.app_context else ""
        self.prompt = PromptHandler.for_class(type(self), language)
        self._reme_skill = self.prompt.load_skill("reme")

    async def _start(self) -> None:
        """Report the SDK once the application's logging settings are active."""
        if self.SDK_PACKAGE:
            try:
                sdk_version = metadata.version(self.SDK_PACKAGE)
            except metadata.PackageNotFoundError:
                sdk_version = "unknown"
            self.logger.info(f"Agent SDK name={self.name} package={self.SDK_PACKAGE} version={sdk_version}")

    @property
    def cwd(self) -> Path:
        """Working directory shared by the agent's shell and file tools.

        Defaults to the project root. Override via the ``cwd`` init argument;
        a relative value resolves against the workspace root.
        """
        if not self._cwd:
            return self.project_path
        cwd = Path(self._cwd)
        return cwd if cwd.is_absolute() else (self.workspace_path / cwd)

    def set_system_prompt(self, prompt: str) -> "BaseAgentWrapper":
        """Set the agent's system prompt. Returns self for chaining."""
        self.kwargs["system_prompt"] = prompt
        return self

    def get_session_system_prompt(self, prompt: str) -> str | dict[str, Any]:
        """Adapt a Runtime's role instructions to the backend's native prompt format."""
        return prompt

    def get_base_instructions(self, tool_names: list[str] | None = None) -> str:
        """Render the shared rules and packaged workspace skill in the application language."""
        timezone = self.app_context.app_config.timezone if self.app_context else None
        now = datetime.now(resolve_timezone(timezone))
        rules = self.prompt.prompt_format(
            "base_instructions",
            app_timezone=timezone or str(now.tzinfo),
            now=now.isoformat(),
        )
        chinese = self.prompt.language == "zh"
        parts = [rules, self._reme_skill]
        if tool_names is not None:
            label = "本轮可用的 ReMe 工具" if chinese else "ReMe tools available this turn"
            parts.append(f"{label}\n{', '.join(tool_names) or ('无' if chinese else 'None')}")
        return "\n\n".join(parts)

    def add_job_tools(self, job_tools: list[str]) -> "BaseAgentWrapper":
        """Append job names as tools to the agent. Returns self for chaining."""
        if self.kwargs.get("job_tools") != "all":
            self.kwargs.setdefault("job_tools", []).extend(job_tools)
        return self

    @property
    def project_path(self) -> Path:
        """Default working directory, resolved relative to the ReMe workspace."""
        if not self._project_path:
            return self.workspace_path
        project_path = Path(self._project_path).expanduser()
        if not project_path.is_absolute():
            project_path = self.workspace_path / project_path
        return project_path.resolve(strict=False)

    @property
    def subprocess_environment(self) -> dict[str, str]:
        """Configured environment variables for child agent processes."""
        if self.app_context is None:
            return {}
        return self.app_context.app_config.environment

    def set_output_schema(self, schema: dict | type[BaseModel]) -> "BaseAgentWrapper":
        """Set a JSON schema for structured output. Accepts dict or BaseModel class. Returns self for chaining."""
        self.kwargs["output_schema"] = self._normalize_output_schema(schema)
        return self

    @staticmethod
    def _normalize_output_schema(schema: Any) -> dict | None:
        """Return a JSON-serializable output schema shared by every backend."""
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            return schema.model_json_schema()
        if schema is None or isinstance(schema, dict):
            return schema
        raise TypeError("output_schema must be a JSON schema dict or BaseModel class")

    @staticmethod
    def _resolve_injected_job_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
        """Collect server-owned kwargs merged into every job tool call.

        ``injected_job_kwargs`` values are enforced constraints added by the
        wrapper after receiving the model's tool arguments; the model can
        neither see nor override them. ``tool_context_id`` keeps its dedicated
        option but is carried through the same mechanism.
        """
        injected = dict(kwargs.get("injected_job_kwargs") or {})
        if tool_context_id := kwargs.get("tool_context_id"):
            injected["tool_context_id"] = tool_context_id
        return injected

    def _resolve_job_tools(self, job_tools: list[str] | Literal["all"], *, sandbox=None) -> list["BaseJob"]:
        """Resolve the actual service and invocation scope before binding tools."""
        if not job_tools or (job_tools == "all" and self.app_context is None):
            return []
        if self.app_context is None:
            raise RuntimeError("Cannot resolve job_tools without an app_context")
        visible = set(visible_jobs(self.app_context, tools_only=True))
        private = private_job.get()
        if private and private.enabled and self.app_context.jobs.get(private.name) is private:
            visible.add(private.name)
        if self.transfer_dir is None:
            visible.difference_update(FILE_TRANSFER_JOBS)
        elif sandbox == "read-only":
            visible.discard("download")
        if job_tools == "all":
            names = sorted(visible)
        elif isinstance(job_tools, list):
            names = list(dict.fromkeys(job_tools))
        else:
            raise ValueError("job_tools must be 'all' or a list of job names")
        for name in names:
            if name not in self.app_context.jobs:
                raise KeyError(f"Job '{name}' not found in app_context.jobs")
            if name not in visible:
                raise ValueError(f"Job is unavailable as an Agent tool: {name}")
        return [self.app_context.jobs[name] for name in names]

    def _bound_tools(self, options):
        jobs = self._resolve_job_tools(options.get("job_tools") or [], sandbox=options.get("sandbox"))
        return [
            TransferTool(job.name, self.transfer_dir, job=job) if job.name in FILE_TRANSFER_JOBS else job
            for job in jobs
        ]

    def _append_system_prompt(self, prompt, section):
        """Combine the shared instructions and the agent role."""
        return "\n\n".join(filter(None, (prompt, section)))

    def _merged_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Merge component defaults with call-time kwargs; call-time values win."""
        merged = {"native_tools": self.native_tools, **self.kwargs, **kwargs}
        if "skills" in merged:
            raise TypeError("Agent wrappers do not accept skills")
        if "output_schema" in merged:
            merged["output_schema"] = self._normalize_output_schema(merged["output_schema"])
        return merged

    @staticmethod
    def _chunk(chunk_type: ChunkEnum = ChunkEnum.CONTENT, **kwargs: Any) -> StreamChunk:
        """Create a StreamChunk with a short backend-friendly call site."""
        return StreamChunk(chunk_type=chunk_type, **kwargs)

    def _record_token_usage(self, usage: TokenUsage) -> None:
        """Add one completed invocation to the application token tree."""
        if self.app_context is None:
            return
        counters = getattr(self.app_context, "metadata", None)
        if not isinstance(counters, dict):
            return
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
    ) -> AgentReply:
        """Build the same portable fields for every backend."""
        return AgentReply(
            session_id=session_id,
            result=result or "",
            structured_output=structured_output,
            usage=usage.model_dump() if usage is not None else None,
            status=status,
            error=error,
            raw=raw,
            events=[],
        )

    async def reply(self, inputs: Any, **kwargs) -> AgentReply:
        """Collect the same execution used by streaming; errors and cancellation propagate."""
        return await collect_reply(self.reply_stream(inputs, **kwargs))

    async def compact_session(self, session_id: str) -> None:
        """Request compaction of one persisted agent session."""
        raise NotImplementedError(f"{type(self).__name__} does not support session compaction")

    async def create_session(self, **kwargs) -> str:
        """Create an empty native session using the current wrapper and call options."""
        options = await self._session_options(kwargs)
        return await self._create_session(**options)

    async def _create_session(self, **kwargs) -> str:
        raise NotImplementedError(f"{type(self).__name__} does not support session creation")

    async def release_session(self, session_id: str) -> None:
        """Release idle runtime resources; persisted session history remains available."""

    @asynccontextmanager
    async def session_guard(self, session_id: str, *, expected_revision: str):
        """Hold generation and append writers while committing a content-dependent decision."""
        raise NotImplementedError("This agent backend does not support guarded decisions")
        yield  # pylint: disable=unreachable

    async def session_exists(self, session_id: str) -> bool:
        """Check whether a session can be resumed without generating a reply."""
        raise NotImplementedError(f"{type(self).__name__} does not support session existence checks")

    async def get_session_path(self, session_id: str) -> Path | None:
        """Return the native session file path, or None when no path is available.

        The returned path may precede file creation. Lookup errors propagate.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support session path lookup")

    async def get_tool_calls(self, session_id: str, turn_id: str | None = None) -> list[dict[str, Any]] | None:
        """Read saved calls for a turn, or None when only live events are available."""

    async def read_session(self, session_id: str) -> SessionSnapshot:
        """Read display history without waiting for the session to become idle."""
        raise NotImplementedError(f"{type(self).__name__} does not support session reading")

    async def get_session_status(self, session_id: str) -> SessionStatus:
        """Read activity without resuming or waiting for the session."""
        raise NotImplementedError(f"{type(self).__name__} does not support session status")

    async def append_session(
        self,
        session_id: str,
        content: str,
        *,
        message_id: str,
        role: Literal["user", "assistant"] = "assistant",
        timeout: float = 30,
        expected_turn_id: str | None = None,
        expected_revision: str | None = None,
        delivery: str = "idle",
    ) -> SessionMessage:
        """Append a user or assistant message once without generating a reply.

        The optional revision guard rejects any changed display content; the turn guard checks only its anchor.
        Idle delivery waits for generation. Immediate delivery submits during
        generation and may wait until a native processing/SDK event boundary.

        Successful return confirms native persistence, not merely input-queue acceptance.
        Acceptance need not interrupt the current model request or start another turn.
        A timeout or cancellation after submission does not prove rejection: retry with
        the same message_id, role and content. An already accepted request keeps its
        original identity and is recovered before applying guards for a new append.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support session appending")

    async def _session_options(self, kwargs):
        """Resolve tools from current defaults and call arguments, including on resume and fork."""
        options = self._merged_kwargs(kwargs)
        if not isinstance(options["native_tools"], bool):
            raise ValueError("native_tools must be a boolean")
        jobs = self._resolve_job_tools(options.get("job_tools", "all"), sandbox=options.get("sandbox"))
        options["job_tools"] = [job.name for job in jobs]
        defaults = self.kwargs.get("injected_job_kwargs") or {}
        if defaults and "injected_job_kwargs" in kwargs:
            injected = kwargs["injected_job_kwargs"] or {}
            grants = {**defaults, **injected}
            if "_allowed_paths" in defaults:
                grants["_allowed_paths"] = PathRestrictions.combine(defaults, injected)
            options["injected_job_kwargs"] = grants
        return options

    async def reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Stream one invocation with its current tools."""
        options = await self._session_options(kwargs)
        async with aclosing(self._reply_stream(inputs, **options)) as stream:
            async for chunk in stream:
                yield chunk

    async def _reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Implement one backend execution."""
        raise NotImplementedError
        yield  # pylint: disable=unreachable
