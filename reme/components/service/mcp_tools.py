"""Shared MCP tool registration for services that expose ReMe jobs."""

from typing import Any

from ...core.job_scope import (
    is_tool_job,
    service_tool_scope,
    tool_arguments,
    tool_parameters,
)
from ..job import BaseJob


def image_content(answer):
    """Convert a model-ready preview to a single MCP image block."""
    from mcp.types import ImageContent

    from ...schema.shell import ViewImageResult

    preview = ViewImageResult.model_validate(answer)
    header, separator, data = preview.image_url.partition(",")
    if not separator or not data or not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError("expected a base64 image data URL")
    return ImageContent(mime_type=header.removeprefix("data:").removesuffix(";base64"), data=data)


def add_mcp_job(
    server: Any,
    job: BaseJob,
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
    job: BaseJob, *, registered_names: set[str], injected_job_kwargs: dict[str, Any], tool_error_on_failure: bool
) -> Any:
    """Build a tool bound to an existing job and server-owned arguments."""
    from fastmcp.exceptions import ToolError
    from fastmcp.tools import FunctionTool, ToolResult

    if not is_tool_job(job):
        return None

    async def execute_tool(**kwargs):
        try:
            kwargs = tool_arguments(kwargs, injected_job_kwargs, owner="the MCP server")
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        with service_tool_scope(registered_names):
            response = await job(**kwargs)
        image_result = getattr(job, "result_kind", "auto") == "image"
        if (tool_error_on_failure or image_result) and not response.success:
            raise ToolError(str(response.answer))
        text, previews = response.tool_content(getattr(job, "result_kind", "auto"))
        if previews:
            from mcp.types import TextContent

            blocks = [TextContent(type="text", text=text)] if text is not None else []
            return ToolResult(content=[*blocks, *map(image_content, previews)])
        return response.answer

    parameters = tool_parameters(job.parameters, injected_job_kwargs)
    parameters.setdefault("type", "object")

    return FunctionTool(
        name=job.name,
        description=job.description,
        fn=execute_tool,
        parameters=parameters,
    )
