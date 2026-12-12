"""Search the public web, then extract a user-selected URL through WebRouter's local MCP server."""

import argparse
import asyncio
import sys
from urllib.parse import urlparse

from fastmcp.client import StdioTransport

from reme.components.client import MCPClient

WEBROUTER_VERSION = "0.17.0"
WEBROUTER_COMMAND = "uvx"
WEBROUTER_ARGS = [
    "--no-config",
    "--python",
    ">=3.11",
    "--from",
    f"webrouter[mcp]=={WEBROUTER_VERSION}",
    "web-router-mcp",
]
WEBROUTER_ENV = {
    "WEB_ROUTER_MCP_TOOLS": "search,extract",
    "WEB_ROUTER_MCP_LOAD_ENV": "off",
    "WEB_ROUTER_MCP_CWD_ENV": "off",
    "WEB_ROUTER_MCP_REMEMBERED_ENV": "off",
}


def create_client() -> MCPClient:
    """Create ReMe's MCP client for a local, keyless WebRouter stdio process."""
    transport = StdioTransport(command=WEBROUTER_COMMAND, args=WEBROUTER_ARGS, env=WEBROUTER_ENV)
    return MCPClient(transport=transport, timeout=90)


def validate_url(value: str) -> str:
    """Accept absolute HTTP(S) URLs without embedded credentials."""
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise argparse.ArgumentTypeError("extract URL must be an absolute http:// or https:// URL")
    if parsed.username is not None or parsed.password is not None:
        raise argparse.ArgumentTypeError("extract URL must not include embedded credentials")
    try:
        parsed.port
    except ValueError as exc:
        raise argparse.ArgumentTypeError("extract URL has an invalid port") from exc
    return value


async def run_example(topic: str, url: str, client: MCPClient, emit=print) -> None:
    """Discover and call only WebRouter's search and extract tools; do not write to ReMe memory."""
    async with client:
        available = {tool["name"] for tool in await client.list_actions()}
        required = {"search", "extract"}
        missing = sorted(required - available)
        if missing:
            raise RuntimeError(f"WebRouter MCP server is missing required tools: {', '.join(missing)}")

        emit(f"## Search: {topic}")
        async for result in client(action="search", query=topic):
            emit(result)

        emit(f"## Extract: {url}")
        async for result in client(action="extract", urls=[url]):
            emit(result)


def main(argv: list[str] | None = None) -> int:
    """Run the opt-in example from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", help="what to search for on the public web")
    parser.add_argument("url", type=validate_url, help="HTTP(S) page or PDF URL to extract after searching")
    args = parser.parse_args(argv)
    try:
        asyncio.run(run_example(args.topic, args.url, create_client()))
    except Exception as exc:  # Report subprocess and MCP failures to the caller.
        print(f"WebRouter MCP request failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
