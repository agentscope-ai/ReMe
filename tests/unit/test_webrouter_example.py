"""Offline tests for the opt-in WebRouter stdio MCP example."""

import argparse
import asyncio
import sys
from unittest.mock import AsyncMock

import pytest
from fastmcp.client import StdioTransport

from integrations.webrouter import example
from reme.components.client import MCPClient


class FakeClient:
    """Mimic the MCPClient methods used by the example."""

    def __init__(self, actions=None, responses=None):
        self.list_actions = AsyncMock(return_value=actions or [])
        self.calls = []
        self.responses = responses or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc_info):
        return None

    def __call__(self, action, **kwargs):
        self.calls.append((action, kwargs))

        async def stream():
            for response in self.responses.get(action, []):
                yield response

        return stream()


def test_create_client_uses_reme_stdio_and_restricts_environment(monkeypatch):
    """The client uses a pinned local MCP server and disables ambient project env lookup."""
    created = []

    def make_transport(**kwargs):
        created.append(kwargs)
        return object()

    monkeypatch.setattr(example, "StdioTransport", make_transport)

    client = example.create_client()

    assert isinstance(client, MCPClient)
    assert created == [
        {
            "command": "uvx",
            "args": [
                "--no-config",
                "--python",
                ">=3.11",
                "--from",
                "webrouter[mcp]==0.17.0",
                "web-router-mcp",
            ],
            "env": {
                "WEB_ROUTER_MCP_TOOLS": "search,extract",
                "WEB_ROUTER_MCP_LOAD_ENV": "off",
                "WEB_ROUTER_MCP_CWD_ENV": "off",
                "WEB_ROUTER_MCP_REMEMBERED_ENV": "off",
            },
        }
    ]
    assert client.transport is not None
    assert client.timeout == 90


def test_validate_url_accepts_http_and_pdf_and_rejects_unsafe_forms():
    """The requested resource must be an absolute credential-free HTTP(S) URL."""
    assert example.validate_url("https://example.com/article") == "https://example.com/article"
    assert example.validate_url("https://example.com/paper.pdf") == "https://example.com/paper.pdf"
    assert example.validate_url("http://example.com/article") == "http://example.com/article"
    with pytest.raises(argparse.ArgumentTypeError, match="absolute http"):
        example.validate_url("file:///etc/passwd")
    with pytest.raises(argparse.ArgumentTypeError, match="absolute http"):
        example.validate_url("example.com/article")
    with pytest.raises(argparse.ArgumentTypeError, match="embedded credentials"):
        example.validate_url("https://user:password@example.com/article")
    with pytest.raises(argparse.ArgumentTypeError, match="invalid port"):
        example.validate_url("https://example.com:bad/article")


def test_run_example_discovers_and_calls_search_then_extract():
    """The example uses the WebRouter tool names and argument schemas without memory writes."""
    client = FakeClient(
        actions=[{"name": "search"}, {"name": "extract"}],
        responses={"search": ["search result"], "extract": ["page text"]},
    )
    output = []
    topic, url = "agent memory benchmarks", "https://example.com/paper.pdf"

    asyncio.run(example.run_example(topic, url, client, output.append))

    assert client.list_actions.await_count == 1
    assert client.calls == [("search", {"query": topic}), ("extract", {"urls": [url]})]
    assert output == [f"## Search: {topic}", "search result", f"## Extract: {url}", "page text"]


def test_run_example_fails_before_dispatch_when_required_tool_is_missing():
    """A server missing a required tool produces a clear error before making calls."""
    client = FakeClient(actions=[{"name": "search"}])

    with pytest.raises(RuntimeError, match="extract"):
        asyncio.run(example.run_example("topic", "https://example.com", client))

    assert not client.calls


def test_main_reports_mcp_failures(monkeypatch, capsys):
    """A subprocess or tool-discovery failure becomes a concise nonzero CLI result."""
    monkeypatch.setattr(example, "create_client", lambda: FakeClient(actions=[]))

    assert example.main(["topic", "https://example.com"]) == 1
    assert "missing required tools" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_real_local_stdio_mcp_server(monkeypatch):
    """ReMe's MCPClient launches and calls a real stdio MCP server without network access."""
    monkeypatch.setenv("REME_WEBROUTER_TEST_PARENT_SECRET", "must-not-be-forwarded")
    server_script = """
import os
from fastmcp import FastMCP

server = FastMCP("webrouter-test")

@server.tool
def search(query: str) -> str:
    inherited = os.environ.get("REME_WEBROUTER_TEST_PARENT_SECRET", "not inherited")
    return f"local results for {query}; parent variable: {inherited}"

@server.tool
def extract(urls: list[str]) -> str:
    return f"local page for {urls[0]}"

server.run(transport="stdio")
"""
    transport = StdioTransport(
        command=sys.executable,
        args=["-c", server_script],
        env=example.WEBROUTER_ENV,
    )
    emitted = []

    await example.run_example("offline MCP test", "https://example.com", MCPClient(transport=transport), emitted.append)

    assert "local results for offline MCP test; parent variable: not inherited" in emitted
    assert "local page for https://example.com" in emitted
