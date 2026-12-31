"""Render ReMe results as native MCP content."""

from .output import file_tool_content


def result(job, response):
    content = file_tool_content(job, response)
    if content is None:
        return None
    from fastmcp.tools import ToolResult
    from mcp.types import ContentBlock, TextContent

    from reme_app.utils import image_content

    text, images = content
    blocks: list[ContentBlock] = [] if text is None else [TextContent(type="text", text=text)]
    blocks.extend(image_content(image) for image in images)
    return ToolResult(content=blocks, is_error=not response.success)
