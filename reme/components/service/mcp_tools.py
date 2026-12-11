"""Shared MCP tool registration for services that expose ReMe jobs."""

from typing import Any

from ..job import BaseJob, StreamJob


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
    injected_job_kwargs: dict[str, Any],
    tool_error_on_failure: bool,
) -> bool:
    """Register a non-stream job as an MCP tool on ``server``."""
    tool = make_mcp_job_tool(job, injected_job_kwargs=injected_job_kwargs, tool_error_on_failure=tool_error_on_failure)
    if tool is None:
        return False
    server.add_tool(tool)
    return True


def make_mcp_job_tool(job: BaseJob, *, injected_job_kwargs: dict[str, Any], tool_error_on_failure: bool) -> Any:
    """Build a tool bound to an existing job and server-owned arguments."""
    from fastmcp.exceptions import ToolError
    from fastmcp.tools import FunctionTool, ToolResult

    if isinstance(job, StreamJob):
        return None

    async def execute_tool(**kwargs):
        conflicts = sorted(injected_job_kwargs.keys() & kwargs.keys())
        if conflicts:
            names = ", ".join(conflicts)
            raise ToolError(
                f"{names} injected by the MCP server and cannot be provided by the caller",
            )
        kwargs.update(injected_job_kwargs)
        response = await job(**kwargs)
        image_result = getattr(job, "result_kind", "auto") == "image"
        if (tool_error_on_failure or image_result) and not response.success:
            raise ToolError(str(response.answer))
        if image_result:
            return ToolResult(content=[image_content(response.answer)])
        return response.answer

    parameters = dict(job.parameters or {})
    # MCP requires object inputs even when a job leaves its schema implicit.
    parameters.setdefault("type", "object")
    injected_names = injected_job_kwargs.keys()
    if "properties" in parameters:
        parameters["properties"] = {
            name: schema for name, schema in parameters["properties"].items() if name not in injected_names
        }
    if "required" in parameters:
        parameters["required"] = [name for name in parameters["required"] if name not in injected_names]

    return FunctionTool(
        name=job.name,
        description=job.description,
        fn=execute_tool,
        parameters=parameters,
    )
