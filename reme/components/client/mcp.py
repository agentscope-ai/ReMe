"""MCP client for ReMe services."""

from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

from ...constants import DEFAULT_MCP_PATH, DEFAULT_MCP_SSE_PATH
from ...core.job_scope import tool_name
from ...core.registry import R
from .base import BaseClient, api_token_headers

if TYPE_CHECKING:
    from mcp.types import CallToolResult

_VALID_TRANSPORTS = {"sse", "stdio", "streamable-http"}


@R.register("mcp")
class MCPClient(BaseClient):
    """MCP client that communicates with ReMe MCP service via fastmcp.Client.

    Usage:
        # SSE (default)
        client = MCPClient(host="localhost", port=8000)
        async with client:
            async for text in client(action="my_tool", query="hello"):
                print(text)

        # Streamable HTTP
        client = MCPClient(transport="streamable-http", host="localhost", port=8000)

        # Stdio
        client = MCPClient(transport="stdio", command="python", args=["server.py"])

        # Custom transport object
        from fastmcp.client import SSETransport
        client = MCPClient(transport=SSETransport(url="http://host:port/sse"))
    """

    def __init__(
        self,
        transport: str | Any = "sse",
        host: str | None = None,
        port: int | None = None,
        timeout: float = 30.0,
        mcp_path: str = DEFAULT_MCP_PATH,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if isinstance(transport, str) and transport not in _VALID_TRANSPORTS:
            raise ValueError(f"Unknown transport: {transport!r}, expected one of {sorted(_VALID_TRANSPORTS)}")

        if isinstance(transport, str) and transport != "stdio":
            self.host, self.port = self._resolve_service_address(host, port)

        self.mcp_path = mcp_path
        self.transport = transport
        self.timeout = timeout

    def build_transport(self):
        if not isinstance(self.transport, str):
            return self.transport

        from fastmcp.client import SSETransport, StdioTransport, StreamableHttpTransport

        transport_map = {
            "sse": SSETransport,
            "stdio": StdioTransport,
            "streamable-http": StreamableHttpTransport,
        }
        cls = transport_map[self.transport]

        if self.transport == "stdio":
            command = self.kwargs.get("command", "")
            args = self.kwargs.get("args", [])
            return cls(command=command, args=args)

        path = DEFAULT_MCP_SSE_PATH if self.transport == "sse" else self.mcp_path
        url = self._build_service_url(self.host, self.port, path)
        headers = api_token_headers()
        if not headers:
            return cls(url=url)

        def token_client(**options):
            # Keep the SDK's timeout and auth defaults when disabling redirects for token-bearing requests.
            from mcp.shared._httpx_utils import create_mcp_http_client

            options.pop("follow_redirects", None)
            client = create_mcp_http_client(**options)
            client.follow_redirects = False
            return client

        return cls(url=url, headers=headers, httpx_client_factory=token_client)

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
        text = self._extract_text(result)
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
        if self.client is not None:
            await self.client.__aexit__(None, None, None)
            self.client = None

    @staticmethod
    def _extract_text(result: "CallToolResult") -> str:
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
