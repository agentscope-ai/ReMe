"""Codex agent sessions backed by an application-owned app-server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .....core.job_scope import agent_tools
from .....core.registry import R
from .....enumeration import ChunkEnum
from .....schema import AgentReply, StreamChunk, TokenUsage
from .....utils.concurrency import finish_cleanup
from ...codex_app_server import BaseCodexAppServer, SdkCodexAppServer
from ..base import BaseAgentWrapper
from .events import event_to_chunks

if TYPE_CHECKING:
    from openai_codex import AsyncThread, RunInput
    from openai_codex.types import Notification


@dataclass
class _TurnUsage:
    """Invocation-local usage derived from monotonic thread counters."""

    baseline: TokenUsage
    usage: TokenUsage | None = None

    def update(self, total: TokenUsage) -> None:
        """Keep reported spending separate from synthetic context estimates."""
        current = TokenUsage(
            input_tokens=max(0, total.input_tokens - self.baseline.input_tokens),
            output_tokens=max(0, total.output_tokens - self.baseline.output_tokens),
        )
        if current.total_tokens or self.usage is not None:
            self.usage = current


@R.register("codex")
class CodexAgentWrapper(BaseAgentWrapper):
    """Configure agents while sharing transport, authentication and session locks."""

    SDK_PACKAGE = "openai-codex"
    _CALL_OPTIONS = BaseAgentWrapper._CALL_OPTIONS | {"model", "summary", "service_tier", "ephemeral"}
    _CONFIG_OPTIONS = BaseAgentWrapper._CONFIG_OPTIONS | {
        "approval_mode",
        "config",
        "model_provider",
        "personality",
        "sandbox_network_access",
        "service_name",
        "session_start_source",
        "thread_source",
    }

    def __init__(self, app_server: str = "default", **kwargs) -> None:
        super().__init__(**kwargs)
        self.app_server = self.bind(app_server, BaseCodexAppServer, default_factory=SdkCodexAppServer, optional=False)
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @staticmethod
    def _enum(enum_cls: Any, value: Any, default: Any = None) -> Any:
        if value is None:
            return default
        return value if isinstance(value, enum_cls) else enum_cls(value)

    def _thread_options(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        from openai_codex import ApprovalMode, Sandbox
        from openai_codex.types import Personality, ThreadSource, ThreadStartSource

        resume = kwargs.get("resume")
        config = dict(kwargs.get("config") or {})
        if agent_tools.get() is not None:
            # Only ReMe's role, configured Skill catalog, task and bound tools belong in a batch.
            for key in ("features.memories", "features.hooks", "skills.include_instructions"):
                config.pop(key, None)
            config.update(
                project_doc_max_bytes=0,
                developer_instructions="",
                include_environment_context=False,
                include_permissions_instructions=False,
                include_apps_instructions=False,
                include_collaboration_mode_instructions=False,
                skills={**config.get("skills", {}), "include_instructions": False},
                features={**config.get("features", {}), "memories": False, "hooks": False},
            )
        if kwargs.get("sandbox") == "workspace-write" and kwargs.get("sandbox_network_access") is not None:
            config["sandbox_workspace_write.network_access"] = kwargs["sandbox_network_access"]
        options = {
            "approval_mode": self._enum(ApprovalMode, kwargs.get("approval_mode"), ApprovalMode.deny_all),
            "config": config,
            "cwd": str(self.cwd),
            "model": kwargs.get("model"),
            "model_provider": kwargs.get("model_provider"),
            # Let Codex resolve an unspecified policy on resume. Runtimes supply their policy on cold resumes.
            "sandbox": self._enum(
                Sandbox,
                kwargs.get("sandbox"),
                None if resume else Sandbox.full_access,
            ),
            "service_tier": kwargs.get("service_tier"),
        }
        fork = kwargs.get("fork_session")
        if fork or not resume:
            options.update(
                ephemeral=kwargs.get("ephemeral"),
                thread_source=self._enum(ThreadSource, kwargs.get("thread_source")),
            )
        if fork:
            if kwargs.get("ephemeral"):
                # Paginated ephemeral forks require excludeTurns; inherited model context is unchanged.
                options["include_turns"] = False
            if kwargs.get("personality") is not None:
                options["config"]["personality"] = kwargs["personality"]
            return options
        options["personality"] = self._enum(Personality, kwargs.get("personality"))
        if not resume:
            # Codex persists base instructions at creation, even before the first turn.
            options.update(
                base_instructions=self.system_prompt,
                service_name=kwargs.get("service_name"),
                session_start_source=self._enum(ThreadStartSource, kwargs.get("session_start_source")),
            )
        return options

    @asynccontextmanager
    async def _session(
        self,
        kwargs: dict[str, Any],
        *,
        server: BaseCodexAppServer | None = None,
        keep_empty: bool = False,
    ) -> AsyncIterator[AsyncThread]:
        thread_id = kwargs.get("resume") or ""
        fork = bool(kwargs.get("fork_session"))
        if fork and not thread_id:
            raise ValueError("fork_session=True requires resume")
        jobs = self._bound_tools(kwargs)
        BaseCodexAppServer.validate_job_tools(jobs)
        await self.start()
        self._active += 1
        self._idle.clear()
        try:
            server = server or self.app_server
            async with server.thread(
                thread_id,
                fork=fork,
                options=self._thread_options(kwargs),
                native_tools=kwargs["native_tools"],
                turn_options=self._turn_options(kwargs),
                jobs=jobs,
                injected=kwargs.get("injected_job_kwargs") or {},
                keep_empty=keep_empty,
            ) as thread:
                yield thread
        finally:
            self._active -= 1
            if not self._active:
                self._idle.set()

    async def _close(self) -> None:
        await self._idle.wait()

    async def _interrupt(self, turn) -> None:
        try:
            await turn.interrupt()
        except Exception as exc:
            self.logger.warning(f"Failed to interrupt Codex turn {turn.id}: {exc}")

    async def _turn_stream(
        self, server: BaseCodexAppServer, turn: Any, usage: _TurnUsage
    ) -> AsyncIterator[Notification]:
        """Observe only this turn's reported spending, including compaction calls."""
        stream = turn.stream()
        try:
            async for event in stream:
                if event.method == "thread/tokenUsage/updated":
                    if event.payload.turn_id != turn.id:
                        continue
                    total = server.update_token_usage(
                        turn.thread_id,
                        TokenUsage.from_provider(event.payload.token_usage.total),
                    )
                    usage.update(total)
                yield event
        finally:
            await stream.aclose()

    def _finish_reply(self, session_id, completed, items, native_usage, usage, output_schema) -> AgentReply:
        """Build the native TurnResult and portable outcome from this turn's events."""
        from openai_codex import TurnResult

        by_id = {item.root.id: item for item in items}
        by_id.update({item.root.id: item for item in completed.items})
        items = list(by_id.values())
        final_response = None
        fallback = None
        for wrapped in reversed(items):
            item = wrapped.root
            if item.type != "agentMessage":
                continue
            if item.phase is not None and item.phase.value == "final_answer":
                final_response = item.text
                break
            if item.phase is None and fallback is None:
                fallback = item.text
        if final_response is None:
            final_response = fallback
        result = TurnResult(
            id=completed.id,
            status=completed.status,
            error=completed.error,
            started_at=completed.started_at,
            completed_at=completed.completed_at,
            duration_ms=completed.duration_ms,
            final_response=final_response,
            items=items,
            usage=native_usage,
        )
        status = completed.status.value
        error = completed.error.message if completed.error else None
        structured_output = None
        if status == "completed" and output_schema is not None:
            try:
                structured_output = json.loads(final_response or "")
            except json.JSONDecodeError:
                status = "failed"
                error = "Codex returned invalid JSON for the requested output_schema"
        return self._reply_result(
            session_id=session_id,
            result=final_response,
            structured_output=structured_output,
            usage=usage,
            status=status,
            error=error,
            raw=self._serialize(result),
        )

    async def _create_session(self, **kwargs) -> str:
        """Start an empty thread with the current instructions and tools."""
        created = kwargs.get("fork_session") or not kwargs.get("resume")
        thread = None
        try:
            async with self._session(kwargs, keep_empty=True) as thread:
                return thread.id
        except BaseException:
            if created and thread is not None:
                with suppress(Exception, asyncio.CancelledError):
                    await finish_cleanup(self.app_server.release_session(thread.id))
            raise

    async def get_session_path(self, session_id: str) -> Path | None:
        """Locate the native session file without loading its history or waiting for a turn."""
        await self.start()
        return await self.app_server.get_session_path(session_id)

    def _turn_options(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Resolve persistent turn settings, excluding invocation-scoped output schemas."""
        from openai_codex import ApprovalMode
        from openai_codex.types import Personality, ReasoningEffort, ReasoningSummary

        options = {
            "approval_mode": self._enum(ApprovalMode, kwargs.get("approval_mode")),
            "cwd": str(self.cwd),
            "effort": self._enum(ReasoningEffort, kwargs.get("effort")),
            "model": kwargs.get("model"),
            "personality": self._enum(Personality, kwargs.get("personality")),
            "service_tier": kwargs.get("service_tier"),
            "summary": self._enum(ReasoningSummary, kwargs.get("summary")),
        }
        if kwargs.get("fork_session"):
            options.pop("cwd")
        return {key: value for key, value in options.items() if key in kwargs or key == "cwd"}

    async def _reply_stream(self, inputs: RunInput, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Execute once, retaining every notification and a complete terminal outcome."""
        output_schema = kwargs.get("output_schema")
        emitted_usage = None
        await self.start()
        server = self.app_server.for_context() if agent_tools.get() is not None else self.app_server
        async with self._session(kwargs, server=server) as thread:
            usage = _TurnUsage(await server.token_usage(thread.id))
            turn = await server.turn(thread, inputs, output_schema=output_schema)
            stream = self._turn_stream(server, turn, usage)
            items, native_usage, completed = [], None, None
            try:
                async for event in stream:
                    payload = event.payload
                    if event.method == "item/completed" and payload.turn_id == turn.id:
                        items.append(payload.item)
                    elif event.method == "thread/tokenUsage/updated" and payload.turn_id == turn.id:
                        native_usage = payload.token_usage
                    update = usage.usage if usage.usage != emitted_usage else None
                    native = self._serialize(event)
                    chunks = event_to_chunks(native, thread.id, usage=update)
                    if event.method == "thread/tokenUsage/updated":
                        emitted_usage = usage.usage
                    if event.method == "turn/completed":
                        if payload.turn.id != turn.id:
                            continue
                        completed = payload.turn
                        native_completion = native
                    else:
                        if not chunks:
                            chunks = [self._chunk(ChunkEnum.DATA, chunk=None, metadata={"visibility": "diagnostic"})]
                        chunks[0].metadata["native"] = native
                    for chunk in chunks:
                        chunk.session_id = thread.id
                        chunk.turn_id = chunk.turn_id or turn.id
                        yield chunk
                if completed is None:
                    raise RuntimeError("Codex turn completed event not received")
                result = self._finish_reply(thread.id, completed, items, native_usage, usage.usage, output_schema)
            finally:
                if usage.usage is not None:
                    self._record_token_usage(usage.usage)
                if completed is None:
                    await self._interrupt(turn)
                await stream.aclose()
        yield self._chunk(
            ChunkEnum.REPLY_END,
            event="end",
            session_id=result["session_id"],
            turn_id=completed.id,
            status=result["status"],
            chunk={key: value for key, value in result.items() if key != "events"},
            metadata={
                "native": native_completion,
                "turn_id": completed.id,
                "duration_ms": completed.duration_ms,
                "error": result["error"],
            },
        )
