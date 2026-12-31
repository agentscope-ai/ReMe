"""Store one native AgentScope state per session."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from agentscope.message import ToolCallBlock, ToolCallState, ToolResultBlock, ToolResultState
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.state import AgentState

from ....core.agent_sessions import FileSessions, SessionOwner
from ....utils.concurrency import complete_in_thread
from ....utils.workspace_files import WorkspaceFiles

DEFAULT_SESSION_MAX_BYTES = 256 * 1024 * 1024


class AsSessionStore(FileSessions):
    """A live fork can copy native state before the current turn is saved."""

    def __init__(self, root: Path, *, max_bytes: int = DEFAULT_SESSION_MAX_BYTES):
        super().__init__(WorkspaceFiles(root, max_bytes=max_bytes))
        self._active: dict[str, AgentState] = {}

    def path(self, session_id: str) -> Path:
        """Contain lookups within the configured session directory, including external storage."""
        session_id = self.validate_id(session_id)
        return self.files.path(f"{session_id}/state.json")

    async def _load(self, session_id: str) -> AgentState:
        def read():
            data = json.loads(self.files.read(self.path(session_id)))
            if not isinstance(data, dict) or data.keys() != AgentState.model_fields.keys():
                raise ValueError("Invalid AgentScope session fields")
            state = AgentState.model_validate(data)
            if state.session_id != session_id:
                raise ValueError("AgentScope session ID does not match its file")
            return state

        return await asyncio.to_thread(read)

    async def save(self, state: AgentState) -> None:
        def write():
            self.files.write(self.path(state.session_id), state.model_dump_json())

        await complete_in_thread(write)

    @asynccontextmanager
    async def open(
        self, options: dict[str, Any], mode: PermissionMode, *, owner: SessionOwner | None = None
    ) -> AsyncIterator[AgentState]:
        """Serialize writes to the target. A fork copies the source without interrupting its turn."""
        source, target = self.resolve(
            resume=options.get("resume"),
            session_id=options.get("session_id"),
            fork_session=options.get("fork_session", False),
        )
        if source and owner:
            await owner.check(source)
        async with self.lease(target):
            if target != source and self.path(target).exists():
                raise FileExistsError(f"AgentScope session already exists: {target}")
            if not source:
                state = AgentState(session_id=target)
            elif source == target:
                state = await self._load(source)
            else:
                live = self._active.get(source)
                state = live.model_copy(deep=True) if live is not None else await self._load(source)
                state.session_id = target
                self._seal_fork(state)
            if owner and target != source:
                await owner.check(target, create=True)
            state.permission_context = PermissionContext(mode=mode)
            self._active[target] = state
            try:
                yield state
            finally:
                del self._active[target]

    @staticmethod
    def _seal_fork(state: AgentState):
        """Copy data, never executing tasks: finish dangling tools only in the detached branch."""
        for native in state.context:
            completed = {block.id for block in native.get_content_blocks("tool_result")}
            for call in list(native.get_content_blocks("tool_call")):
                if isinstance(call, ToolCallBlock) and call.id not in completed:
                    call.state = ToolCallState.FINISHED
                    native.content.append(
                        ToolResultBlock(
                            id=call.id,
                            name=call.name,
                            output="Source turn was still running when forked.",
                            state=ToolResultState.INTERRUPTED,
                        ),
                    )
