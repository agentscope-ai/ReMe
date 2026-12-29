"""Build native tools for an AgentScope turn in the configured workspace."""

import asyncio
import os
import signal
import subprocess
from contextlib import suppress
from typing import Any, Literal

from agentscope.message import Base64Source, DataBlock, TextBlock
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import (
    Bash,
    Edit,
    ExecResult,
    FunctionTool,
    Glob,
    Grep,
    LocalBackend,
    Read,
    ToolBase,
    ToolChunk,
    Write,
)

from ....core.agent_tools import tool_content, tool_name
from ....utils.concurrency import finish_cleanup
from ....utils.images import image_content


class WorkspaceBackend(LocalBackend):
    """Local backend pinned to the agent cwd and configured environment.

    Some AgentScope builtin tools use ``backend.getcwd()`` for default search
    paths or safety checks. Pinning it here keeps those operations aligned with
    the cwd passed to Bash. Tools that require absolute file paths still keep
    their own validation behavior. Subprocesses receive the startup environment
    configured by the application in addition to the parent
    process environment.
    """

    def __init__(self, cwd: str, environment: dict[str, str] | None = None) -> None:
        super().__init__()
        self._workspace_cwd = cwd
        self._environment = {**os.environ, **(environment or {})}

    async def getcwd(self) -> str:
        """Return the configured workspace directory."""
        return self._workspace_cwd

    async def exec_shell(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run a local subprocess with the configured agent environment."""
        kwargs: dict[str, Any] = {
            "env": self._environment,
            "stderr": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
        }
        if cwd is not None:
            kwargs["cwd"] = cwd
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        else:
            kwargs["start_new_session"] = True

        try:
            process = await asyncio.create_subprocess_exec(*command, **kwargs)
        except (FileNotFoundError, NotADirectoryError, OSError) as exc:
            return ExecResult(exit_code=127, stdout=b"", stderr=str(exc).encode("utf-8"))

        async def stop():
            with suppress(ProcessLookupError):
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            await process.communicate()

        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            await finish_cleanup(stop())
            if isinstance(exc, asyncio.CancelledError):
                raise
            return ExecResult(exit_code=-1, stdout=b"", stderr=b"timed out")
        return ExecResult(exit_code=process.returncode or 0, stdout=stdout, stderr=stderr)


class BypassAnalysisBash(Bash):
    """Bash variant that delegates permission decisions to PermissionEngine.

    AgentScope's built-in Bash performs bypass-immune static analysis before
    the engine can apply `permission_mode: bypass`. For this app we want the
    configured permission mode to be authoritative.
    """

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Bypass Bash static analysis and let the permission engine decide."""
        return PermissionDecision(
            behavior=PermissionBehavior.PASSTHROUGH,
            message="Bash static analysis skipped; delegating to permission engine.",
        )


def bind_tools(jobs):
    def bind(job):
        async def invoke(**arguments):
            result = await job.invoke(arguments)
            if not result.success:
                raise ValueError(tool_content(result)[0])
            value, previews = tool_content(result)
            blocks: list[TextBlock | DataBlock] = [TextBlock(text=value)] if value is not None else []
            for preview in previews:
                image = image_content(preview)
                blocks.append(DataBlock(source=Base64Source(data=image.data, media_type=image.mime_type)))
            return ToolChunk(content=blocks)

        return FunctionTool(
            invoke,
            name=tool_name(job),
            description=job.description,
            input_schema=job.schema(),
            is_concurrency_safe=False,
        )

    return [bind(job) for job in jobs]


def builtin_tools(
    names: list[str] | Literal["all"],
    *,
    cwd: str,
    environment: dict[str, str],
    sequential_tool_calls: bool = False,
) -> list[ToolBase]:
    """Return selected AgentScope built-in tools rooted at ``cwd``."""
    backend = WorkspaceBackend(cwd, environment)
    factories = {
        "bash": lambda: BypassAnalysisBash(cwd=cwd, backend=backend),
        "edit": lambda: Edit(backend=backend),
        "glob": lambda: Glob(backend=backend),
        "grep": lambda: Grep(backend=backend),
        "read": lambda: Read(backend=backend),
        "write": lambda: Write(backend=backend),
    }
    if names != "all" and not isinstance(names, list):
        raise ValueError("builtin_tools must be a list of tool names or 'all'")

    tools: list[ToolBase] = []
    for name in factories if names == "all" else names:
        key = name.lower()
        if key not in factories:
            allowed = ", ".join(factories)
            raise ValueError(f"Unknown builtin tool {name!r}; expected one of: {allowed}")
        tools.append(factories[key]())

    if sequential_tool_calls:
        for tool in tools:
            tool.is_concurrency_safe = False
    return tools
