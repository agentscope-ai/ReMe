"""HTTP service: expose jobs through JSON/SSE endpoints and MCP tools."""

import asyncio
import os
import warnings
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import BaseRoute, Route
from starlette.types import Send

from .api_access import ApiAccess
from .base_service import BaseService
from ...core.registry import R
from ..job import BaseJob, StreamJob
from ...constants import (
    DEFAULT_MCP_PATH,
    OPENAPI_SCHEMA_PATH,
    REME_API_TOKEN,
    REME_DEFAULT_HOST,
    REME_DEFAULT_PORT,
    REME_SSE_DONE_MARKER,
    SSE_MEDIA_TYPE,
)
from ...schema import Request, Response
from ...utils.async_utils import finish_cleanup
from ...utils.streaming import execute_stream_task
from .resource_upload import register_resource_upload
from .web_static import resolve_web_static_dir
from .mcp_tools import add_mcp_job

if TYPE_CHECKING:
    from ...core.application import Application


# uvicorn 0.41 still imports these deprecated websockets symbols on startup,
# even though we don't use WebSocket. Silence just those specific warnings.
_WEBSOCKET_DEPRECATION_PATTERNS = (
    r".*websockets\.legacy is deprecated.*",
    r".*WebSocketServerProtocol is deprecated.*",
)
_SSE_HEARTBEAT_INTERVAL = 15


class _JobStreamingResponse(StreamingResponse):
    """Own the body while sending chunks to the client."""

    async def stream_response(self, send: Send) -> None:
        # A failed send leaves the body suspended at a yield.
        async with aclosing(self.body_iterator):
            await super().stream_response(send)


@R.register("http")
class HttpService(BaseService):
    """Expose jobs through JSON/SSE endpoints and streamable HTTP MCP."""

    def __init__(
        self,
        host: str = REME_DEFAULT_HOST,
        port: int = REME_DEFAULT_PORT,
        web_enabled: bool = False,
        accept_resource_uploads: bool = False,
        web_static_dir: str | None = None,
        mcp_enabled: bool = True,
        mcp_path: str = DEFAULT_MCP_PATH,
        mcp_stateless_http: bool = False,
        injected_job_kwargs: dict[str, Any] | None = None,
        tool_error_on_failure: bool = False,
        public_origins: list[str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.host: str = host
        self.public_origins = public_origins or []
        self.port: int = port
        self.web_enabled = web_enabled
        self.accept_resource_uploads = accept_resource_uploads
        if accept_resource_uploads and mcp_enabled and mcp_path == "/files":
            raise ValueError("MCP endpoint conflicts with /files")
        self.web_static_dir = web_static_dir
        self.mcp_enabled = mcp_enabled
        self.mcp_path = self._validate_mcp_path(mcp_path)
        self.mcp_stateless_http = mcp_stateless_http
        self.injected_job_kwargs = dict(injected_job_kwargs or {})
        self.tool_error_on_failure = tool_error_on_failure
        self.mcp_server = None
        self.mcp_app = None
        self._public_routes: list[BaseRoute] = []

    # ----- BaseService contract ------------------------------------------

    def build_service(self, app: "Application", *, api_token: str | None = None) -> None:
        """Create one FastAPI app containing JSON/SSE and optional MCP routes."""
        from fastmcp.utilities.lifespan import combine_lifespans

        lifespan = self._lifespan(app, self.host, self.port)
        servers = self.app_context.components.get("codex_app_server", {}) if self.app_context else {}
        # TLS listeners may use certificates that cannot be verified through a loopback address.
        if self.kwargs.get("ssl_certfile") or self.kwargs.get("ssl_keyfile"):
            servers = {}
        if self.mcp_enabled:
            from fastmcp import FastMCP

            self.mcp_server = FastMCP(name=app.config.app_name)
            self.mcp_app = self.mcp_server.http_app(
                path=self.mcp_path,
                transport="streamable-http",
                stateless_http=self.mcp_stateless_http,
            )
            lifespan = combine_lifespans(lifespan, self.mcp_app.lifespan)

        self.service = FastAPI(
            title=app.config.app_name,
            lifespan=lifespan,
            openapi_url=OPENAPI_SCHEMA_PATH,
        )
        self._public_routes.clear()
        self.service.add_middleware(
            ApiAccess,
            host=self.host,
            public_origins=self.public_origins,
            token=os.getenv(REME_API_TOKEN, "") if api_token is None else api_token,
            routes=self.service.routes,
            public_routes=self._public_routes,
            workspace=app.config.workspace_dir if self.accept_resource_uploads else None,
        )
        if self.accept_resource_uploads:
            register_resource_upload(self.service, Path(app.config.workspace_dir), app.config.resource_dir)
        for server in servers.values():
            gateway = server.jobs_mcp
            self.service.router.lifespan_context = combine_lifespans(
                gateway.app.lifespan,
                self.service.router.lifespan_context,
            )
            route = Route(gateway.path, endpoint=gateway, methods=["GET", "POST", "DELETE"])
            self.add_public_route(route)
        cors_origins = ["*"]
        self.service.add_middleware(
            CORSMiddleware,  # type: ignore[arg-type]
            allow_origins=cors_origins,
            allow_credentials="*" not in cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        if self.mcp_app is not None:
            # Forward the exact path to the complete FastMCP ASGI app. Copying
            # only its routes would bypass its middleware and application state;
            # mounting it would make the trailing-slash path canonical instead.
            self.service.router.routes.append(
                Route(
                    self.mcp_path,
                    endpoint=self.mcp_app,
                    include_in_schema=False,
                ),
            )

    def add_public_route(self, route: BaseRoute) -> None:
        """Install a route that owns its own access check."""
        self.service.router.routes.append(route)
        self._public_routes.append(route)

    def add_jobs(self, app: "Application") -> None:
        """Validate reserved routes before the shared tolerant registration loop."""
        for name, job in app.context.jobs.items():
            if job.enabled and job.enable_serve and (self.jobs is None or name in self.jobs):
                self._check_job_route(name)
        super().add_jobs(app)

    def _check_job_route(self, name: str) -> None:
        if self.accept_resource_uploads and name == "files":
            raise ValueError("Job name 'files' conflicts with the /files endpoint")
        if self.mcp_enabled and f"/{name}" == self.mcp_path:
            raise ValueError(f"Job name '{name}' conflicts with the MCP endpoint {self.mcp_path!r}")

    def add_job(self, job: BaseJob) -> bool:
        """Register HTTP routes for every job and MCP tools for non-stream jobs."""
        self._check_job_route(job.name)
        if isinstance(job, StreamJob):
            self._add_stream_job(job)
        else:
            self._add_json_job(job)
            if self.mcp_server is not None:
                add_mcp_job(
                    self.mcp_server,
                    job,
                    injected_job_kwargs=self.injected_job_kwargs,
                    tool_error_on_failure=self.tool_error_on_failure,
                )
        return True

    def start_service(self, app: "Application") -> None:
        """Run uvicorn, suppressing unrelated websocket deprecation noise."""
        for pattern in _WEBSOCKET_DEPRECATION_PATTERNS:
            warnings.filterwarnings(
                "ignore",
                category=DeprecationWarning,
                message=pattern,
            )
        uvicorn.run(self.service, host=self.host, port=self.port, **self.kwargs)

    def finalize_service(self, app: "Application") -> None:
        """Serve the optional workspace UI after all job endpoints are registered."""
        del app
        if not self.web_enabled:
            return

        static_dir = resolve_web_static_dir(self.web_static_dir)
        if static_dir is None:
            self.logger.info("Web workspace is unavailable; no static build was found")
            return

        start = len(self.service.routes)
        index_file = static_dir / "index.html"
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            self.service.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="web-assets",
            )

        no_cache_headers = {"Cache-Control": "no-cache, no-store, must-revalidate"}
        post_only_paths = {
            route.path
            for route in self.service.routes
            if "POST" in (getattr(route, "methods", None) or set())
            and "GET" not in (getattr(route, "methods", None) or set())
        }

        @self.service.get("/{full_path:path}", include_in_schema=False)
        async def workspace_spa(full_path: str):
            if full_path in {"docs", "redoc", "openapi.json"}:
                raise HTTPException(status_code=404, detail="Not Found")
            if f"/{full_path}" in post_only_paths:
                raise HTTPException(
                    status_code=405,
                    detail="Method Not Allowed",
                    headers={"Allow": "POST"},
                )

            if full_path and not Path(full_path).is_absolute():
                static_file = (static_dir / full_path).resolve()
                if static_file.is_relative_to(static_dir) and static_file.is_file():
                    return FileResponse(static_file)

            return FileResponse(index_file, headers=no_cache_headers)

        self._public_routes.extend(self.service.routes[start:])

    # ----- Endpoint factories --------------------------------------------

    @staticmethod
    def _validate_mcp_path(path: str) -> str:
        """Return a canonical, non-reserved absolute path for the MCP endpoint."""
        if not path.startswith("/") or path == "/" or path.endswith("/"):
            raise ValueError(
                "mcp_path must start with '/', must not be '/', and must not end with '/'",
            )
        if "//" in path or any(segment in {".", ".."} for segment in path.split("/")):
            raise ValueError("mcp_path must use non-empty literal path segments")
        if any(char in path for char in "{}?#%\\") or any(
            char.isspace() or ord(char) < 32 or ord(char) == 127 for char in path
        ):
            raise ValueError("mcp_path must be a literal URL path without route, query, or fragment syntax")
        if path in {"/assets", "/docs", "/redoc", OPENAPI_SCHEMA_PATH}:
            raise ValueError(f"mcp_path conflicts with reserved HTTP path {path!r}")
        return path

    def _add_json_job(self, job: BaseJob) -> None:
        """Register a job as POST /{job.name} returning a JSON Response."""

        async def endpoint(request: Request) -> Response:
            return await job(**request.model_dump(exclude_unset=True))

        self.service.post(
            f"/{job.name}",
            response_model=Response,
            description=job.description,
        )(endpoint)

    def _add_stream_job(self, job: StreamJob) -> None:
        """Register a StreamJob as POST /{job.name} streaming chunks as text/event-stream."""

        async def endpoint(request: Request) -> StreamingResponse:
            stream_queue: asyncio.Queue = asyncio.Queue(maxsize=job.stream_queue_size)

            async def body() -> AsyncGenerator[bytes, None]:
                task = asyncio.create_task(
                    job(stream_queue=stream_queue, **request.model_dump(exclude_unset=True)),
                )
                async with aclosing(execute_stream_task(stream_queue, task, job.name)) as chunks:
                    pending = None
                    try:
                        yield b": keep-alive\n\n"
                        while True:
                            pending = asyncio.create_task(anext(chunks))
                            while not (await asyncio.wait({pending}, timeout=_SSE_HEARTBEAT_INTERVAL))[0]:
                                yield b": keep-alive\n\n"
                            try:
                                chunk = pending.result()
                            except StopAsyncIteration:
                                return
                            payload = REME_SSE_DONE_MARKER if chunk.done else chunk.model_dump_json()
                            yield f"data:{payload}\n\n".encode()
                            if chunk.done:
                                return
                    finally:
                        if not task.done():
                            self.logger.info(f"Stream job '{job.name}' connection closed before completion")
                        if pending is not None and not pending.done():
                            pending.cancel()
                        if not task.done():
                            task.cancel()
                        await finish_cleanup(
                            asyncio.gather(*([pending] if pending else []), task, return_exceptions=True),
                        )

            return _JobStreamingResponse(
                body(),
                media_type=SSE_MEDIA_TYPE,
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        self.service.post(f"/{job.name}")(endpoint)
