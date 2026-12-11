"""Session-scoped MCP tools backed by the current Application's jobs."""

import asyncio
import secrets
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Any

from ...constants import normalize_connect_host
from ..job import BackgroundJob, StreamJob
from .loopback_http import LoopbackHTTP
from .mcp_tools import make_mcp_job_tool


class ScopedMCP(LoopbackHTTP):
    """Serve isolated tool catalogs on one authenticated, application-owned endpoint."""

    def __init__(self) -> None:
        super().__init__(self)
        self.path = f"/_reme/jobs/{secrets.token_hex(12)}"
        self.scopes: dict[str, list[Any]] = {}
        self._app: Any = None
        self._http_url: str | None = None

    @property
    def app(self) -> Any:
        """Build one MCP transport; resolve tools separately for every HTTP request."""
        if self._app is None:
            from fastmcp import FastMCP
            from fastmcp.server.dependencies import get_http_headers
            from fastmcp.server.providers import Provider

            scopes = self.scopes

            class JobProvider(Provider):
                """Select the immutable tool binding carried by the request's bearer token."""

                async def _list_tools(self):
                    authorization = get_http_headers(include={"authorization"}).get("authorization", "")
                    return scopes.get(authorization.removeprefix("Bearer "), [])

            self._app = FastMCP("ReMe agent tools", providers=[JobProvider()], tasks=False).http_app(
                path=self.path,
                stateless_http=True,
            )
        return self._app

    def register(self, jobs: list[Any], injected: dict[str, Any]) -> str:
        """Bind selected jobs and a snapshot of the server-owned arguments."""
        if any(isinstance(job, (StreamJob, BackgroundJob)) or not getattr(job, "enabled", True) for job in jobs):
            raise ValueError("MCP tool bindings require enabled request jobs")
        injected = deepcopy(injected)
        token = secrets.token_urlsafe(32)
        self.scopes[token] = [
            make_mcp_job_tool(job, injected_job_kwargs=injected, tool_error_on_failure=True) for job in jobs
        ]
        return token

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            authorization = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
            if not authorization.startswith("Bearer ") or authorization[7:] not in self.scopes:
                from starlette.responses import Response

                await Response(status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)  # pylint: disable=not-callable

    async def url(self, service) -> str:
        from .http_service import HttpService

        if (
            isinstance(service, HttpService)
            and service.service is not None
            and any(getattr(route, "endpoint", None) is self for route in service.service.routes)
        ):
            if self._http_url is None:
                host = normalize_connect_host(service.host)
                # Background jobs can run before uvicorn finishes binding the main listener.
                async with asyncio.timeout(30):
                    while True:
                        try:
                            _, writer = await asyncio.open_connection(host, service.port)
                        except OSError:
                            await asyncio.sleep(0.01)
                        else:
                            writer.close()
                            await writer.wait_closed()
                            break
                authority = f"[{host}]" if ":" in host else host
                self._http_url = f"http://{authority}:{service.port}{self.path}"
            return self._http_url
        return await self.listen()

    @asynccontextmanager
    async def binding(self, jobs, injected, service):
        """Revoke the binding even when the consuming turn is cancelled."""
        token = self.register(jobs, injected)
        try:
            yield await self.url(service), {"Authorization": f"Bearer {token}"}
        finally:
            self.scopes.pop(token, None)

    async def listen(self) -> str:
        """Start a loopback listener for embedded/CLI hosts that have no HTTP service."""
        return f"{await super().listen()}{self.path}"

    async def close(self) -> None:
        """Stop the optional listener and revoke all tool bindings."""
        try:
            await super().close()
        finally:
            self.scopes.clear()
            self._http_url = None
