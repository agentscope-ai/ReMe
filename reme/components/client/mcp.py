"""MCP client for ReMe services."""

from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

from ...constants import DEFAULT_MCP_PATH, MCP_HTTP
from ...core.job_scope import tool_name
from ...core.registry import R
from ...utils.concurrency import finish_cleanup
from .base import BaseClient
from .connection import api_token_headers, resolve_service_address, service_url

if TYPE_CHECKING:
    from mcp.types import CallToolResult


@R.register("mcp")
class MCPClient(BaseClient):
    """Use Streamable HTTP by default, stdio for a local process, or an SDK transport."""

    def __init__(
        self,
        transport: Any = MCP_HTTP,
        host: str | None = None,
        port: int | None = None,
        timeout: float = 30.0,
        mcp_path: str = DEFAULT_MCP_PATH,
        command: str | None = None,
        args: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if isinstance(transport, str):
            if transport == MCP_HTTP:
                self.host, self.port = resolve_service_address(host, port)
            elif transport != "stdio":
                raise ValueError(f"Unknown MCP transport: {transport!r}")

        if transport != "stdio" and (command is not None or args is not None):
            raise ValueError("command and args require stdio")
        self.command = command
        self.args = args or []
        self.mcp_path = mcp_path
        self.transport = transport
        self.timeout = timeout

    def build_transport(self):
        if not isinstance(self.transport, str):
            return self.transport

        from fastmcp.client import StdioTransport, StreamableHttpTransport

        if self.transport == "stdio":
            if not self.command:
                raise ValueError("stdio requires a command")
            return StdioTransport(command=self.command, args=self.args)

        url = service_url(self.host, self.port, self.mcp_path)
        headers = api_token_headers()
        if not headers:
            return StreamableHttpTransport(url=url)

        def token_client(**options):
            # Keep the SDK's timeout and auth defaults when disabling redirects for token-bearing requests.
            from mcp.shared._httpx_utils import create_mcp_http_client

            options.pop("follow_redirects", None)
            client = create_mcp_http_client(**options)
            client.follow_redirects = False
            return client

        return StreamableHttpTransport(url=url, headers=headers, httpx_client_factory=token_client)

    # pylint: disable=unnecessary-dunder-call
    async def _start(self) -> None:
        if self.client is None:
            from fastmcp import Client

            self.client = Client(self.build_transport(), timeout=self.timeout)
            await self.client.__aenter__()

    async def call_tool_result(self, action: str, arguments: dict) -> "CallToolResult":
        """Return the MCP SDK result with ordered content blocks and its error flag."""
        if self.client is None:
            raise RuntimeError("Client not initialized. Call _start() first.")
        return await self.client.call_tool_mcp(action, arguments)

    # pylint: disable=invalid-overridden-method
    async def _execute(self, action: str, payload: dict) -> AsyncGenerator[str, None]:
        yield await self.call_tool_text(tool_name(action), payload)

    async def call_tool_text(self, name: str, arguments: dict) -> str:
        """Call a tool by its exact wire name and raise on an MCP error."""
        result = await self.call_tool_result(name, arguments)
        text = self.extract_text(result)
        if result.is_error:
            from fastmcp.exceptions import ToolError

            raise ToolError(text)
        return text

    async def list_actions(self) -> list[dict]:
        """Return MCP tool descriptors using the SDK's snake_case field names."""
        if self.client is None:
            raise RuntimeError("Client not initialized. Call _start() first.")
        tools = await self.client.list_tools()
        return [tool.model_dump() for tool in tools]

    # pylint: disable=unnecessary-dunder-call
    async def _close(self) -> None:
        client, self.client = self.client, None
        if client is not None:
            await finish_cleanup(client.__aexit__(None, None, None))

    @staticmethod
    def extract_text(result: "CallToolResult") -> str:
        """Render MCP results for text-only callers without printing binary data."""
        parts = []
        for block in result.content:
            if block.type == "text":
                parts.append(block.text)
            elif block.type in ("image", "audio"):
                parts.append(f"[{block.type}: {block.mime_type}]")
            else:
                parts.append(f"[{block.type}]")
        return "\n".join(parts)
