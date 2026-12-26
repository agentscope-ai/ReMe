"""Shared MCP tool registration for services that expose ReMe jobs."""

from typing import Any

from ...components.client.transfer import TransferTool
from ...constants import FILE_TRANSFER_JOBS
from ...core.job_scope import (
    is_exposed_job,
    invoke_tool,
    tool_name,
    tool_parameters,
)
from ...jobs import BaseJob
from ...utils.mcp import image_content


def add_mcp_job(
    server: Any,
    job: BaseJob | TransferTool,
    *,
    registered_names: set[str] | None = None,
    injected_job_kwargs: dict[str, Any],
    tool_error_on_failure: bool,
) -> bool:
    """Register a non-stream job as an MCP tool on ``server``."""
    if registered_names is None:
        registered_names = set()
    tool = make_mcp_job_tool(
        job,
        registered_names=registered_names,
        injected_job_kwargs=injected_job_kwargs,
        tool_error_on_failure=tool_error_on_failure,
    )
    if tool is None:
        return False
    server.add_tool(tool)
    registered_names.add(job.name)
    return True


def make_mcp_job_tool(
    job: BaseJob | TransferTool,
    *,
    registered_names: set[str],
    injected_job_kwargs: dict[str, Any],
    tool_error_on_failure: bool,
) -> Any:
    """Build a tool bound to an existing job and server-owned arguments."""
    from fastmcp.exceptions import ToolError
    from fastmcp.tools import FunctionTool, ToolResult

    if not is_exposed_job(job, allow_streams=False):
        return None
    if job.name in FILE_TRANSFER_JOBS and not isinstance(job, TransferTool):
        return None

    async def execute_tool(**kwargs):
        injected = injected_job_kwargs
        if job.name == "restart_service" and "launch.restart" in job.app_context.metadata:
            from fastmcp.server.dependencies import get_http_request

            # A stateful MCP session serves several HTTP requests on the same task.
            try:
                request = get_http_request()
            except RuntimeError:
                pass  # In-process FastMCP client.
            else:
                injected = {**injected, "_defer_restart": request.scope["reme.defer_restart"]}
        try:
            response = await invoke_tool(job, kwargs, injected, registered_names, owner="the MCP server")
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        image_result = job.result_kind == "image"
        if not response.success and (tool_error_on_failure or image_result or job.name in FILE_TRANSFER_JOBS):
            raise ToolError(str(response.answer))
        text, previews = response.tool_content(job.result_kind)
        if previews:
            from mcp.types import TextContent

            blocks = [TextContent(type="text", text=text)] if text is not None else []
            return ToolResult(content=[*blocks, *map(image_content, previews)])
        return text if isinstance(response.answer, str) else response.answer

    parameters = tool_parameters(job, injected_job_kwargs)
    parameters.setdefault("type", "object")

    return FunctionTool(
        name=tool_name(job.name),
        description=job.description,
        fn=execute_tool,
        parameters=parameters,
    )
