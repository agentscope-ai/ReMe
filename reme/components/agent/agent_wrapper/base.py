"""Base agent wrapper component."""

import asyncio
import json
import re
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from datetime import datetime
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel

from ....constants import FILE_TRANSFER_JOBS
from ....core.component import BaseComponent
from ....core.job_scope import visible_jobs
from ....enumeration import ChunkEnum, ComponentEnum
from ....schema import (
    AgentReply,
    SessionMessage,
    SessionSnapshot,
    SessionStatus,
    SkillSpec,
    StreamChunk,
    TokenUsage,
)
from ....schema.agent_reply import AgentReplyStatus, collect_reply
from ....schema.agent_skill import SKILL_LIST
from ....schema.launch import validate_public_values
from ....utils.concurrency import complete_in_thread
from ....utils.prompt import PromptHandler
from ....utils.timezone import resolve_timezone
from ....utils.workspace_files import WorkspaceFiles
from ...client.transfer import TransferTool, transfer_directory
from .skills import reme_skill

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
    _SKILL_PROMPT_KEY: ClassVar[str] = "system_prompt"
    SDK_PACKAGE: ClassVar[str | None] = None
    SESSION_BACKEND: ClassVar[str | None] = None
    TOKEN_COUNTER_PREFIX: ClassVar[str] = "__token_counter"

    def __init__(
        self,
        cwd: str | Path | None = None,
        project_path: str | Path | None = None,
        native_tools: bool = False,
        transfer_dir: str | Path | None = None,
        **kwargs,
    ) -> None:
        """Enable backend tools alongside ReMe jobs for new sessions only when requested."""
        if not isinstance(native_tools, bool):
            raise ValueError("native_tools must be a boolean")
        super().__init__(**kwargs)
        self.native_tools = native_tools
        self.transfer_dir = transfer_directory(transfer_dir) if transfer_dir else None
        self._cwd = cwd
        self._project_path = project_path
        language = self.app_context.app_config.language if self.app_context else ""
        self.prompt = PromptHandler(language=language.lower().replace("_", "-").split("-")[0])
        for cls in reversed(type(self).__mro__):
            self.prompt.load_prompt_by_class(cls)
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
        parts = [rules, reme_skill(chinese)]
        if tool_names is not None:
            label = "本会话已授权的 ReMe 工具" if chinese else "ReMe tools granted in this session"
            parts.append(f"{label}\n{', '.join(tool_names) or ('无' if chinese else 'None')}")
        return "\n\n".join(parts)

    def add_job_tools(self, job_tools: list[str]) -> "BaseAgentWrapper":
        """Append job names as tools to the agent. Returns self for chaining."""
        if self.kwargs.get("job_tools") != "all":
            self.kwargs.setdefault("job_tools", []).extend(job_tools)
        return self

    def set_skills(self, skills: list[SkillSpec | dict]) -> "BaseAgentWrapper":
        """Set workspace file references for the ReMe skills prompt."""
        self.kwargs["skills"] = [spec.model_dump() for spec in SKILL_LIST.validate_python(skills)]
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
        """Append one ReMe skills section to the effective role prompt."""
        return "\n\n".join(filter(None, (prompt, section)))

    def _merged_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Merge component defaults with call-time kwargs; call-time values win."""
        merged = {**self.kwargs, **kwargs}
        skills = SKILL_LIST.validate_python(merged.pop("skills", []))
        if skills:
            if len({skill.name for skill in skills}) != len(skills):
                raise ValueError("Duplicate ReMe skill name")
            files = WorkspaceFiles(self.workspace_path)
            lines = []
            for skill in skills:
                if not files.path(skill.path).is_file():
                    raise FileNotFoundError(f"ReMe skill file is missing: {skill.path}")
                lines.append(f"- {skill.name}: {' '.join(skill.description.split())} (`{skill.path}`)")
            section = self.prompt.prompt_format(
                "reme_skills",
                workspace_dir=self.workspace_path,
                entries="\n".join(lines),
            )
            key = self._SKILL_PROMPT_KEY
            merged[key] = self._append_system_prompt(merged.get(key), section)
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
        """Create an empty native session and pin the same contract used by its first turn."""
        options, binding = await self._session_options(kwargs)
        session_id = await self._create_session(**options)
        if binding is not None:
            await self._save_binding(session_id, binding)
        return session_id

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

    _binding_options = (
        "native_tools",
        "job_tools",
        "builtin_tools",
        "tools",
        "injected_job_kwargs",
        "sandbox",
        "approval_mode",
        "permission_mode",
        "additional_directories",
        "allowed_tools",
        "disallowed_tools",
        "sandbox_network_access",
        "add_dirs",
        "setting_sources",
        "tool_context_id",
    )

    _native_binding_options = ("config", "mcp_servers", "permission_config")

    async def _binding(self, options, saved=None):
        selected = {key: options[key] for key in self._binding_options if key in options}
        validate_public_values(selected)
        jobs = {}
        limits = {}
        names = frozenset(selected.get("job_tools", []))
        injected = options.get("injected_job_kwargs") or {}
        for job in self._resolve_job_tools(selected.get("job_tools", []), sandbox=options.get("sandbox")):
            steps, scopes, declared = [], [], {}
            for index, (step, opts) in enumerate(job.step_specs):
                steps.append(f"{step.__module__}.{step.__qualname__}")
                grants = {}
                if hasattr(step, "session_grants"):
                    previous = None
                    if saved is not None:
                        prior = saved["jobs"].get(job.name, {}).get("scopes", [])
                        if index >= len(prior) or not isinstance(prior[index], dict):
                            raise ValueError(f"The storage bound to {job.name} changed; start a new session")
                        previous = prior[index]
                    grants = await step(**opts).session_grants(
                        job.name, names, (job.kwargs, self.kwargs.get("injected_job_kwargs") or {}, injected), previous
                    )
                else:
                    # Plugin Steps without an executable scope must retain their exact declared policy.
                    policy = {
                        key: opts[key]
                        for key in ("file_system", "read_paths", "write_paths", "ops", "commands")
                        if key in opts
                    }
                    if policy:
                        declared[str(index)] = self._serialize(policy)
                scopes.append(grants)
            jobs[job.name] = {"input_schema": self._serialize(job.parameters), "steps": steps, "scopes": scopes}
            if job.name in FILE_TRANSFER_JOBS:
                jobs[job.name]["transfer_dir"] = str(self.transfer_dir)
                jobs[job.name]["input_schema"] = TransferTool.parameters
            if declared:
                jobs[job.name]["declared_scopes"] = declared
            if any(scopes):
                limits[job.name] = scopes
        if limits:
            options["injected_job_kwargs"] = {**injected, "_session_step_grants": limits}
        native = {key: options[key] for key in self._native_binding_options if key in options}
        if toolkit := options.get("toolkit"):
            groups = []
            for group in toolkit.tool_groups:
                if group.mcps or group.skills_or_loaders:
                    raise ValueError("Persistent custom toolkits require locally declared functions")
                groups.append([group.name, [(tool.name, tool.input_schema, tool.is_read_only) for tool in group.tools]])
            native["toolkit"] = groups
        digest = sha256(json.dumps(self._serialize(native), sort_keys=True).encode()).hexdigest()
        return {
            "format": 2,
            "jobs": jobs,
            "options": self._serialize(selected),
            "cwd": str(Path(options.get("cwd", self.cwd)).resolve()),
            "native_settings": digest,
        }

    def _binding_path(self, session_id):
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
            raise ValueError("Invalid session identifier")
        root = self.agent_root / "thread_bindings"
        return WorkspaceFiles(root).path(
            Path(self.backend or self.SESSION_BACKEND or type(self).__name__) / (session_id + ".json")
        )

    async def _load_binding(self, session_id):
        """Read the pinned contract for native session operations and ordinary turns."""
        if self.SDK_PACKAGE == "openai-codex":
            await self.start()
            saved = self.app_server.temporary_binding(session_id)
            if saved is not None:
                return saved
        path = self._binding_path(session_id)
        return await asyncio.to_thread(WorkspaceFiles(path.parent).read_json, path, None)

    async def _session_options(self, kwargs):
        """Restore the original tool contract before entering any SDK."""
        options = {"native_tools": self.native_tools, **self.kwargs, **kwargs}
        codex = self.SDK_PACKAGE == "openai-codex"
        resume, session_id, fork = options.get("resume"), options.get("session_id"), options.get("fork_session")
        if resume and session_id:
            if codex and resume != session_id or not codex and not fork:
                raise ValueError(
                    "session_id cannot be used with resume unless both identify the same Codex thread "
                    "or a new fork is requested"
                )
            if not codex and fork and session_id == resume:
                raise ValueError("A fork must have a different session_id")
        resume = resume or (session_id if codex else None)
        if not isinstance(options["native_tools"], bool):
            raise ValueError("native_tools must be a boolean")
        if not resume or self.app_context is None or self.SDK_PACKAGE is None:
            jobs = self._resolve_job_tools(options.get("job_tools", "all"), sandbox=options.get("sandbox"))
            options["job_tools"] = [job.name for job in jobs]
        if self.app_context is None or self.SDK_PACKAGE is None:
            return options, None
        saved = None
        if resume:
            saved = await self._load_binding(resume)
            if saved is None:
                raise FileNotFoundError(f"Session {resume} or its saved tool binding was not found")
            if (
                saved.get("format") != 2
                or not isinstance(saved.get("options", {}).get("native_tools"), bool)
                or "job_tools" not in saved["options"]
            ):
                raise ValueError("This session has no effective tool binding; start a new session")
            if (self.kwargs.keys() & set(self._binding_options)) - saved["options"].keys():
                raise ValueError("The permissions configured for this session have changed")
            for key in self._binding_options:
                # "all" on resume refers to the concrete grant pinned at creation.
                if key == "job_tools" and kwargs.get(key) == "all":
                    options.pop(key, None)
                    continue
                if key in kwargs and self._serialize(kwargs[key]) != saved["options"].get(key):
                    raise ValueError(f"Cannot change {key} for this session")
                options.pop(key, None)
            options.update(saved["options"])
            if self.SDK_PACKAGE == "claude-agent-sdk":
                if "cwd" in kwargs and str(Path(kwargs["cwd"]).resolve()) != saved["cwd"]:
                    raise ValueError("resuming a Claude session requires its original cwd")
                options["cwd"] = saved["cwd"]
        binding = await self._binding(options, saved)
        if saved is not None and binding != saved:
            raise ValueError("The tools or workspace bound to this session have changed")
        return options, binding

    async def _save_binding(self, session_id, binding):
        if self.SDK_PACKAGE == "openai-codex":
            if self.app_server.bind_temporary(session_id, binding):
                return
        path = self._binding_path(session_id)
        files = WorkspaceFiles(path.parent)

        def commit():
            files.write(path, json.dumps(binding), create_only=True)
            if files.read_json(path, None) != binding:
                raise ValueError("A different tool binding already exists for this session")

        await complete_in_thread(commit)

    async def reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Pin the effective tool contract before returning a persistent conversation ID."""
        options, binding = await self._session_options(kwargs)
        resume = options.get("resume") or (options.get("session_id") if self.SDK_PACKAGE == "openai-codex" else None)
        stored = bool(resume and not options.get("fork_session"))
        async with aclosing(self._reply_stream(inputs, **options)) as stream:
            async for chunk in stream:
                if binding is not None and not stored and chunk.session_id:
                    await self._save_binding(chunk.session_id, binding)
                    stored = True
                yield chunk

    async def _reply_stream(self, inputs: Any, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Implement one backend execution."""
        raise NotImplementedError
        yield  # pylint: disable=unreachable
