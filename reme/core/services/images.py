"""MCP image content shared by agent adapters and tool servers."""


def image_content(answer):
    """Convert a model-ready preview to a single MCP image block."""
    from mcp.types import ImageContent

    from ...schema.shell import ViewImageResult

    preview = ViewImageResult.model_validate(answer)
    header, separator, data = preview.image_url.partition(",")
    if not separator or not data or not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError("expected a base64 image data URL")
    return ImageContent(mime_type=header.removeprefix("data:").removesuffix(";base64"), data=data)
