"""Codex process ownership and session operations shared by transport backends."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...core.agent_sessions import agent_root
from ...core.agent_tools import BoundTool
from ...schema.agent import TokenUsage
from ...schema.config import Settings
from ..base import BaseComponent

if TYPE_CHECKING:
    from openai_codex import AsyncThread, AsyncTurnHandle


class ServerSettings(Settings):
    codex_home: str | Path | None = None


class BaseCodexAppServer(BaseComponent):
    """Own job-tool access and the public Codex session contract."""

    component_type = "codex_app_server"

    settings_model = ServerSettings

    @property
    def session_path(self) -> Path:
        """Persistent Codex state under the workspace, unless an explicit home is configured."""
        if self.settings.codex_home:
            path = Path(self.settings.codex_home).expanduser()
            return path if path.is_absolute() else self.paths.workspace / path
        return agent_root(self) / ".codex"

    def for_context(self) -> BaseCodexAppServer:
        """Select the server for a fresh background batch."""
        return self

    @staticmethod
    def validate_job_tools(jobs: Sequence[BoundTool] | None) -> None:
        """Validate the currently configured job tools."""
        names = set()
        for job in jobs or ():
            if job.name in names:
                raise ValueError(f"Duplicate Codex tool: {job.name}")
            names.add(job.name)
            if not job.config.enabled:
                raise ValueError("Codex job_tools must be enabled")

    @abstractmethod
    async def release_session(self, session_id: str) -> None:
        """Release runtime ownership while retaining native history."""

    @abstractmethod
    async def get_session_path(self, session_id: str) -> Path | None:
        """Locate native session storage."""

    @abstractmethod
    async def wait_idle(self, thread: AsyncThread) -> None:
        """Wait for the native operation while preserving session ownership."""

    @abstractmethod
    async def token_usage(self, thread_id: str) -> TokenUsage:
        """Recover the native cumulative usage baseline."""

    @abstractmethod
    def update_token_usage(self, thread_id: str, total: TokenUsage) -> TokenUsage:
        """Advance a thread's monotonic usage baseline."""

    @abstractmethod
    def turn(
        self,
        thread: AsyncThread,
        inputs: Any,
        *,
        output_schema: dict[str, Any] | None = None,
    ) -> AbstractAsyncContextManager[AsyncTurnHandle]:
        """Authorize tool calls only while the native turn is active."""

    @abstractmethod
    def thread(
        self,
        thread_id: str = "",
        *,
        fork: bool = False,
        options: dict[str, Any] | None = None,
        native_tools: bool = True,
        turn_options: dict[str, Any] | None = None,
        jobs: Sequence[BoundTool] | None = None,
        keep_empty: bool = False,
    ) -> AbstractAsyncContextManager[AsyncThread]:
        """Serialize one conversation while allowing independent threads to run concurrently."""
