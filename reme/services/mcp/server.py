"""MCP service: expose jobs as MCP tools."""

from typing import TYPE_CHECKING, Any

from starlette.middleware import Middleware

from ...components.client.transfer import TransferTool, transfer_directory
from ...constants import FILE_TRANSFER_JOBS, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ...core.registry import R
from ...jobs import BaseJob
from ..access import ApiAccess, validate_python_listener
from ..base import BaseService
from .tools import add_mcp_job

if TYPE_CHECKING:
    from fastmcp.server.server import Transport

    from ...core.application import Application


def embedded_mcp(name: str, path: str, stateless: bool):
    """Build the sub-application. The parent HTTP listener owns the ReMe lifespan."""
    from fastmcp import FastMCP

    server = FastMCP(name=name)
    return server, server.http_app(path=path, transport="streamable-http", stateless_http=stateless)


@R.register("mcp")
class MCPService(BaseService):
    """Expose non-stream jobs as MCP tools over stdio, SSE, or streamable-http."""

    def __init__(
        self,
        transport: "Transport" = "sse",
        host: str = REME_DEFAULT_HOST,
        port: int = REME_DEFAULT_PORT,
        injected_job_kwargs: dict[str, Any] | None = None,
        tool_error_on_failure: bool = False,
        transfer_dir: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if transfer_dir and transport != "stdio":
            raise ValueError("transfer_dir requires local MCP over stdio")
        self.transfer_dir = transfer_directory(transfer_dir) if transfer_dir else None
        self._mcp_jobs: set[str] = set()
        self.mcp_server = None
        self.transport: Transport = transport
        self.host: str = host
        self.port: int = port
        self.injected_job_kwargs = dict(injected_job_kwargs or {})
        self.tool_error_on_failure = tool_error_on_failure

    def build_service(self, app: "Application") -> None:
        """Construct the FastMCP server."""
        from fastmcp import FastMCP

        if self.transport == "stdio":
            lifespan = self._lifespan(app)
        else:
            validate_python_listener(app, self.host, self.api_token)
            lifespan = self._lifespan(app, self.host, self.port)
        self._mcp_jobs.clear()
        self.mcp_server = FastMCP(
            name=app.config.app_name,
            lifespan=lifespan,
        )

    def add_job(self, job: BaseJob) -> bool:
        """Register a non-stream job as an MCP tool; StreamJobs are unsupported."""
        if job.name in FILE_TRANSFER_JOBS and self.transfer_dir:
            job = TransferTool(job.name, self.transfer_dir, job=job)
        return add_mcp_job(
            self.mcp_server,
            job,
            registered_names=self._mcp_jobs,
            injected_job_kwargs=self.injected_job_kwargs,
            tool_error_on_failure=self.tool_error_on_failure,
        )

    async def serve(self, app: "Application") -> None:
        """Run the MCP server; bind host/port only for network transports."""
        self.build_service(app)
        self.add_jobs(app)
        transport_kwargs: dict = {}
        if self.transport != "stdio":
            transport_kwargs["host"] = self.host
            transport_kwargs["port"] = self.port
            transport_kwargs["middleware"] = [Middleware(ApiAccess, token=self.api_token, host=self.host)]
        await self.mcp_server.run_async(
            transport=self.transport,
            show_banner=False,
            **transport_kwargs,
        )
