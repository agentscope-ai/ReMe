"""Call published MCP tools and preserve all content returned by FastMCP."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...core.registry import register
from .base import BaseServiceClient

if TYPE_CHECKING:
    from fastmcp.client.client import CallToolResult


@register("mcp")
class MCPServiceClient(BaseServiceClient):
    async def _start(self):
        from fastmcp import Client

        self.client = Client(self.settings.url, auth=self.settings.token)
        await self.client.__aenter__()

    async def _close(self):
        if hasattr(self, "client"):
            await self.client.__aexit__(None, None, None)

    async def call(self, job: str, /, **params) -> CallToolResult:
        return await self.client.call_tool(job, params)

    async def list_actions(self) -> list[str]:
        return [t.name for t in await self.client.list_tools()]
