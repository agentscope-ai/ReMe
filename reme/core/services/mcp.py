"""ReMe tool visibility and native MCP content."""

from ...constants import FILE_TRANSFER_JOBS


def enabled(full_name: str) -> bool:
    return full_name not in FILE_TRANSFER_JOBS


def result(job, response):
    name = job.full_name
    if name not in {"file-system.view_image", "file-system.shell", "file-system.python"}:
        return None
    from fastmcp.tools import ToolResult
    from mcp.types import TextContent

    from ..job_scope import tool_content
    from ...utils.mcp import image_content

    text, images = tool_content(response, "image" if name.endswith(".view_image") else "auto")
    blocks = [] if text is None else [TextContent(type="text", text=text)]
    blocks.extend(image_content(image) for image in images)
    return ToolResult(content=blocks, is_error=not response.success)
