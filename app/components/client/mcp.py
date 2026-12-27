import os

from ...core.registry import register
from .base import BaseClient


@register("mcp")
class MCPClient(BaseClient):
    async def _start(self):
        from fastmcp import Client

        self.client = Client(self.settings.url, auth=os.environ.get(self.settings.token_env))
        await self.client.__aenter__()

    async def _close(self):
        if hasattr(self, "client"):
            await self.client.__aexit__(None, None, None)

    async def call(self, job: str, **params) -> dict | None:
        return (await self.client.call_tool(job, params)).structured_content

    async def list_actions(self) -> list[str]:
        return [t.name for t in await self.client.list_tools()]
