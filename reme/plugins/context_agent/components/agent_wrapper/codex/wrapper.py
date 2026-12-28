"""Codex agent sessions backed by an application-owned app-server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import field_validator

from reme.app import Ref, register
from reme.app.utils.concurrency import finish_cleanup
from reme.plugins.context_agent.runtime.tools import agent_tools
from reme.plugins.context_agent.schema.agent_reply import AgentOutcome
from reme.plugins.context_agent.schema.stream_chunk import StreamChunk
from reme.plugins.context_agent.schema.token_usage import TokenUsage

from ...codex_app_server import BaseCodexAppServer, SdkCodexAppServer
from ..base import BaseAgentWrapper, WrapperSettings
from .events import event_to_chunks

if TYPE_CHECKING:
    from openai_codex import AsyncThread, RunInput


def _turn_usage(total: TokenUsage, baseline: TokenUsage) -> TokenUsage:
    """Measure this turn against the counters recorded before dispatch."""
    return TokenUsage(
        input_tokens=max(0, total.input_tokens - baseline.input_tokens),
        output_tokens=max(0, total.output_tokens - baseline.output_tokens),
    )


class CodexSettings(WrapperSettings):
    """Validate the selected SDK before committing a worker replacement."""

    model: str | None = None
    sandbox: str | None = None
    summary: str | None = None
    service_tier: str | None = None
    ephemeral: bool = False
    approval_mode: str | None = None
    config: dict | None = None
    model_provider: str | None = None
    personality: str | None = None
    sandbox_network_access: bool = False
    service_name: str | None = None
    session_start_source: str | None = None
    thread_source: str | None = None

    @field_validator("effort", "summary", "sandbox", "approval_mode", "personality", "session_start_source")
    @classmethod
    def validate_option(cls, value, info):
        # Load the optional SDK only for configured Codex options.
        from openai_codex import ApprovalMode, Sandbox
        from openai_codex.types import (
            Personality,
            ReasoningEffort,
            ReasoningSummary,
            ThreadStartSource,
        )

        types = {
            "effort": ReasoningEffort,
            "summary": ReasoningSummary,
            "sandbox": Sandbox,
            "approval_mode": ApprovalMode,
            "personality": Personality,
            "session_start_source": ThreadStartSource,
        }
        if value is None:
            return None
        option = types[info.field_name]
        if option is ReasoningSummary:
            option.model_validate(value)
        elif value not in {member.value for member in option}:
            # Some SDK enums accept unknown values for forward-compatible responses.
            raise ValueError(f"Unknown Codex {info.field_name}")
        return value


@register("codex")
class CodexAgentWrapper(BaseAgentWrapper):
    """Configure agents while sharing transport, authentication and session locks."""

    settings_model = CodexSettings
    app_server = Ref(BaseCodexAppServer, default_factory=SdkCodexAppServer)

    SDK_PACKAGE = "openai-codex"
    _CALL_OPTIONS = BaseAgentWrapper._CALL_OPTIONS | {"model", "summary", "service_tier", "ephemeral"}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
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
        context_batch = agent_tools.get() is not None
        if context_batch:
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
                ephemeral=context_batch or kwargs.get("ephemeral"),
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

    async def _session_server(self) -> BaseCodexAppServer:
        """Use the same Codex home for session creation, turns and path lookup."""
        await self.start()
        return self.app_server.for_context() if agent_tools.get() is not None else self.app_server

    @asynccontextmanager
    async def _session(
        self,
        kwargs: dict[str, Any],
        *,
        keep_empty: bool = False,
    ) -> AsyncIterator[tuple[BaseCodexAppServer, AsyncThread]]:
        """Keep a session on its selected server through dispatch and cleanup."""
        thread_id = kwargs.get("resume") or ""
        fork = bool(kwargs.get("fork_session"))
        if fork and not thread_id:
            raise ValueError("fork_session=True requires resume")
        jobs = self._bound_tools(kwargs)
        server = await self._session_server()
        thread = None
        self._active += 1
        self._idle.clear()
        try:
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
                yield server, thread
        except BaseException:
            if keep_empty and thread is not None and (fork or not thread_id):
                with suppress(Exception, asyncio.CancelledError):
                    await finish_cleanup(server.release_session(thread.id))
            raise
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

    def _finish_reply(self, session_id, completed, items, native_usage, usage, output_schema) -> AgentOutcome:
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
        async with self._session(kwargs, keep_empty=True) as (_, thread):
            return thread.id

    async def get_session_path(self, session_id: str) -> Path | None:
        """Locate the native session file without loading its history or waiting for a turn."""
        server = await self._session_server()
        return await server.get_session_path(session_id)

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
        from openai_codex.generated.notification_registry import notification_turn_id

        output_schema = kwargs.get("output_schema")
        async with self._session(kwargs) as (server, thread):
            baseline = await server.token_usage(thread.id)
            turn = await server.turn(thread, inputs, output_schema=output_schema)
            items = []
            usage = native_usage = completed = None
            async with aclosing(turn.stream()) as stream:
                try:
                    async for event in stream:
                        method, payload = event.method, event.payload
                        event_turn = notification_turn_id(payload)
                        if event_turn is not None and event_turn != turn.id:
                            continue
                        update = None
                        if method == "item/completed":
                            items.append(payload.item)
                        elif method == "thread/tokenUsage/updated":
                            native_usage = payload.token_usage
                            total = server.update_token_usage(thread.id, TokenUsage.from_provider(native_usage.total))
                            current = _turn_usage(total, baseline)
                            if current.total_tokens and current != usage:
                                update = usage = current
                        native = self._serialize(event)
                        chunks = event_to_chunks(native, thread.id, turn.id, usage=update)
                        if method == "turn/completed":
                            completed = payload.turn
                            native_completion = native
                        else:
                            self._attach_native(chunks, native, session_id=thread.id, turn_id=turn.id)
                        for chunk in chunks:
                            yield chunk
                    if completed is None:
                        raise RuntimeError("Codex turn completed event not received")
                    result = self._finish_reply(thread.id, completed, items, native_usage, usage, output_schema)
                finally:
                    if usage is not None:
                        self._record_token_usage(usage)
                    if completed is None:
                        await self._interrupt(turn)
        yield self._reply_end(
            result,
            completed.id,
            metadata={"native": native_completion, "duration_ms": completed.duration_ms},
        )
