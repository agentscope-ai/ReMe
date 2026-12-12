"""MCP service: expose jobs as MCP tools."""

import os
from typing import TYPE_CHECKING, Any

from starlette.middleware import Middleware

from ...constants import REME_API_TOKEN, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ...core.registry import R
from ..job import BaseJob
from .api_access import ApiAccess, validate_python_listener
from .base import BaseService
from .mcp_tools import add_mcp_job

if TYPE_CHECKING:
    from fastmcp.server.server import Transport

    from ...core.application import Application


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
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.api_token = os.getenv(REME_API_TOKEN, "")
        self._mcp_jobs: set[str] = set()
        self.transport: Transport = transport
        self.host: str = host
        self.port: int = port
        self.injected_job_kwargs = dict(injected_job_kwargs or {})
        self.tool_error_on_failure = tool_error_on_failure

    # ----- BaseService contract ------------------------------------------

    def build_service(self, app: "Application") -> None:
        """Construct the FastMCP server."""
        from fastmcp import FastMCP

        if self.transport != "stdio":
            validate_python_listener(app, self.host, self.api_token)
        self._mcp_jobs.clear()
        self.service = FastMCP(
            name=app.config.app_name,
            lifespan=self._lifespan(app, self.host, self.port),
        )

    def add_job(self, job: BaseJob) -> bool:
        """Register a non-stream job as an MCP tool; StreamJobs are unsupported."""
        return add_mcp_job(
            self.service,
            job,
            registered_names=self._mcp_jobs,
            injected_job_kwargs=self.injected_job_kwargs,
            tool_error_on_failure=self.tool_error_on_failure,
        )

    def start_service(self, app: "Application") -> None:
        """Run the MCP server; bind host/port only for network transports."""
        transport_kwargs: dict = {}
        if self.transport != "stdio":
            transport_kwargs["host"] = self.host
            transport_kwargs["port"] = self.port
            transport_kwargs["middleware"] = [Middleware(ApiAccess, token=self.api_token, host=self.host)]
        self.service.run(
            transport=self.transport,
            show_banner=False,
            **transport_kwargs,
        )
