"""Run MCP beside the agent while ReMe owns the remote workspace."""

from contextlib import asynccontextmanager

from ...components.client.http import HttpClient
from ...components.client.mcp import MCPClient
from ...components.client.transfer import TransferTool, transfer_directory
from ...constants import DEFAULT_MCP_PATH, FILE_TRANSFER_JOBS
from .tools import add_mcp_job


@asynccontextmanager
async def local_mcp_server(
    *, transfer_dir: str, host: str | None = None, port: int | None = None, mcp_path: str = DEFAULT_MCP_PATH
):
    """Forward workspace tools unchanged and bind local transfers to the same HTTP service."""
    from fastmcp.server import create_proxy

    directory = transfer_directory(transfer_dir)
    remote = MCPClient(host=host, port=port, mcp_path=mcp_path)
    server = create_proxy(remote.build_transport(), name="ReMe")
    async with HttpClient(host=host, port=port) as http:
        for action in await http.list_actions():
            name = action["action"]
            if (
                name in FILE_TRANSFER_JOBS
                and action.get("method") == "POST"
                and action.get("x-reme-exposure") == "tool"
            ):
                add_mcp_job(
                    server,
                    TransferTool(
                        name,
                        directory,
                        client=http.client,
                        description=action.get("description", ""),
                        language=action["x-reme-language"],
                    ),
                    injected_job_kwargs={},
                    tool_error_on_failure=True,
                )
        yield server


async def serve_stdio(**kwargs):
    """Expose the local bridge only to the process that launched it."""
    async with local_mcp_server(**kwargs) as server:
        await server.run_stdio_async(show_banner=False)
