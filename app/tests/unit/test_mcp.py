"""Check MCP tool publication, native results and response delivery."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from fastmcp import Client, FastMCP
from fastmcp.client.client import CallToolResult
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import ImageContent, TextContent
from reme_app import Application
from reme_app.components.service_client import MCPServiceClient
from reme_app.core import Caller
from reme_app.core.access import current_caller
from reme_app.schema import MCPConfig
from reme_app.services.http import HttpService


async def test_client_preserves_native_content_and_tool_errors():
    server = FastMCP("example")

    @server.tool
    def report(job: str) -> dict:
        return {"name": job}

    @server.tool
    def plain() -> ToolResult:
        return ToolResult(content="only text")

    @server.tool
    def preview() -> ToolResult:
        return ToolResult(
            content=[
                TextContent(type="text", text="preview"),
                ImageContent(type="image", mime_type="image/png", data="YQ=="),
            ]
        )

    @server.tool
    def failed() -> ToolResult:
        return ToolResult(content="unavailable", is_error=True)

    client = MCPServiceClient(settings={"url": "http://test/mcp"})
    async with Client(server) as client.client:
        assert set(await client.list_actions()) == {"report", "plain", "preview", "failed"}
        result = await client.call("report", job="daily")
        assert isinstance(result, CallToolResult) and result.structured_content == {"name": "daily"}
        result = await client.call("plain")
        assert result.structured_content is None
        assert isinstance(result.content[0], TextContent) and result.content[0].text == "only text"
        result = await client.call("preview")
        assert result.structured_content is None
        text, image = result.content
        assert isinstance(text, TextContent) and text.text == "preview"
        assert isinstance(image, ImageContent) and image.data == "YQ==" and image.mime_type == "image/png"
        with pytest.raises(ToolError, match="unavailable"):
            await client.call("failed")


def test_publication_and_custom_restart_receipt(monkeypatch):
    monkeypatch.setenv("APPLICATION_TOKEN", "test")

    class Managed(Application):
        @classmethod
        def mcp_enabled(cls, full_name):
            return full_name != "builtin.help"

        def mcp_result(self, job, response):
            assert current_caller.get() == Caller("admin", "mcp")
            if job.name == "manage_service":
                return ToolResult(content="Reserved " + response.answer["restart_id"])
            return None

    daemon = SimpleNamespace(
        is_started=True,
        manage_service=AsyncMock(return_value={"state": "reserved", "restart_id": "receipt"}),
        confirm_restart=AsyncMock(),
    )
    app = Managed(
        daemon_client=daemon,
        service={"mcp": {"prefix": "demo_"}},
        jobs={"manage_service": {"expose": True, "defaults": {"action": "restart"}}},
    )
    with TestClient(HttpService(app).api) as http:
        http.headers.update({"Accept": "application/json, text/event-stream"})
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        assert http.post("/mcp", json=request).status_code == 401
        http.headers["Authorization"] = "Bearer test"
        tools = http.post("/mcp", json=request).json()["result"]["tools"]
        assert {tool["name"] for tool in tools} == {"demo_version", "demo_health_check", "demo_manage_service"}
        call = dict(request, id=2, method="tools/call", params={"name": "demo_manage_service", "arguments": {}})
        result = http.post("/mcp", json=call).json()["result"]
        assert result["content"][0]["text"] == "Reserved receipt"
        daemon.confirm_restart.assert_awaited_once_with("receipt")


def test_mcp_names_are_literal_and_scoped_to_the_transport():
    mcp = MCPConfig(prefix="demo.v1-")
    assert mcp.tool_name("demo") == "demo.v1-demo"
    assert len(mcp.tool_name("a" * 120)) == 128
    with pytest.raises(ValueError, match="128 characters"):
        mcp.tool_name("a" * 121)
    with pytest.raises(ValueError, match="prefix"):
        MCPConfig(prefix="bad prefix/")
