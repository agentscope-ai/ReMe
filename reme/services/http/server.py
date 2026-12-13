"""HTTP listener for JSON, SSE, binary transfers and optional MCP and Studio."""

import asyncio
import inspect
import warnings
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.routing import BaseRoute, Route

from ...constants import DEFAULT_MCP_PATH, FILE_TRANSFER_JOBS, OPENAPI_SCHEMA_PATH, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ...core.job_scope import published_jobs
from ...core.registry import R
from ...jobs import BaseJob, StreamJob
from ..access import ApiAccess, validate_public_origins, validate_python_listener
from ..base import BaseService
from ..mcp.server import embedded_mcp, validate_mcp_path
from ..mcp.tools import add_mcp_job
from .routes import register_json, register_stream
from .transfer import register_transfer
from .web import mount_web

if TYPE_CHECKING:
    from ...core.application import Application


# uvicorn 0.41 still imports these deprecated websockets symbols on startup,
# even though we don't use WebSocket. Silence just those specific warnings.
_WEBSOCKET_DEPRECATION_PATTERNS = (
    r".*websockets\.legacy is deprecated.*",
    r".*WebSocketServerProtocol is deprecated.*",
)


@R.register("http")
class HttpService(BaseService):
    """Expose jobs through JSON/SSE endpoints and streamable HTTP MCP."""

    def __init__(
        self,
        host: str = REME_DEFAULT_HOST,
        port: int = REME_DEFAULT_PORT,
        web_enabled: bool = False,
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
        self.api: FastAPI
        self.host: str = host
        self._http_jobs: set[str] = set()
        self._mcp_jobs: set[str] = set()
        self.public_origins = public_origins or []
        self.port: int = port
        self.web_enabled = web_enabled
        self.web_static_dir = web_static_dir
        self.mcp_enabled = mcp_enabled
        self.mcp_path = validate_mcp_path(mcp_path)
        self.mcp_stateless_http = mcp_stateless_http
        self.injected_job_kwargs = dict(injected_job_kwargs or {})
        self.tool_error_on_failure = tool_error_on_failure
        self.mcp_server = None
        self.mcp_app = None
        self._public_routes: list[BaseRoute] = []

    @classmethod
    def validate_launch(cls, config, *, authenticated: bool) -> None:
        """Check candidate routes and listener options without binding or starting resources."""
        service = cls(**config.service.backend_options, api_token="")
        validate_python_listener(config.jobs.values(), service.host, authenticated=authenticated)
        validate_public_origins(service.public_origins)
        for name in published_jobs(config.jobs, config.service.jobs):
            service._check_job_route(name)
        inspect.signature(uvicorn.Config).bind(None, **service.kwargs)

    def build_service(self, app: "Application") -> None:
        """Create one FastAPI app containing JSON/SSE and optional MCP routes."""
        lifespan = self._lifespan(app, self.host, self.port)
        validate_python_listener(app.context.jobs.values(), self.host, authenticated=bool(self.api_token.strip()))
        if self.mcp_enabled:
            from fastmcp.utilities.lifespan import combine_lifespans

            self.mcp_server, self.mcp_app = embedded_mcp(app.config.app_name, self.mcp_path, self.mcp_stateless_http)
            lifespan = combine_lifespans(lifespan, self.mcp_app.lifespan)

        self.api = FastAPI(
            title=app.config.app_name,
            lifespan=lifespan,
            openapi_url=OPENAPI_SCHEMA_PATH,
        )
        self._public_routes.clear()
        self._http_jobs.clear()
        self._mcp_jobs.clear()
        self.api.add_middleware(
            ApiAccess,
            host=self.host,
            public_origins=self.public_origins,
            token=self.api_token,
            routes=self.api.routes,
            public_routes=self._public_routes,
            workspace=app.config.workspace_dir,
        )
        for relay in app.context.components.get("anthropic_relay", {}).values():
            path = relay.bind_endpoint(self.host, self.port, tls=bool(self.kwargs.get("ssl_certfile")))
            self.add_public_route(Route(path + "/{rest:path}", endpoint=relay, methods=["POST"]))
        cors_origins = ["*"]
        self.api.add_middleware(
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
            self.api.router.routes.append(
                Route(
                    self.mcp_path,
                    endpoint=self.mcp_app,
                    include_in_schema=False,
                ),
            )

    def add_public_route(self, route: BaseRoute) -> None:
        """Install a route that owns its own access check."""
        self.api.router.routes.append(route)
        self._public_routes.append(route)

    def _check_job_route(self, name: str) -> None:
        if self.mcp_enabled and f"/{name}" == self.mcp_path:
            raise ValueError(f"Job name '{name}' conflicts with the MCP endpoint {self.mcp_path!r}")

    def add_job(self, job: BaseJob) -> bool:
        """Register HTTP routes for every job and MCP tools for non-stream jobs."""
        self._check_job_route(job.name)
        if job.name in FILE_TRANSFER_JOBS:
            register = register_transfer
        elif isinstance(job, StreamJob):
            register = register_stream
        else:
            register = register_json
        register(self.api, job, self._http_jobs, self.injected_job_kwargs)
        if self.mcp_server is not None:
            add_mcp_job(
                self.mcp_server,
                job,
                registered_names=self._mcp_jobs,
                injected_job_kwargs=self.injected_job_kwargs,
                tool_error_on_failure=self.tool_error_on_failure,
            )
        self._http_jobs.add(job.name)
        return True

    def build_server(
        self,
        app: "Application",
        *,
        mount=None,
        managed: bool = False,
        **server_options,
    ) -> uvicorn.Server:
        """Assemble all API routes before the optional Studio fallback."""
        self.build_service(app)
        self.add_jobs(app)
        if mount is not None:
            mount(self)
        if self.web_enabled:
            self._public_routes.extend(mount_web(self.api, self.web_static_dir))
        options = {**self.kwargs, **server_options, "lifespan": "on"}
        # Managed workers share their shutdown deadline with application cleanup.
        if managed:
            drain = options.get("timeout_graceful_shutdown")
            options["timeout_graceful_shutdown"] = 2 if drain is None else max(0, min(2, int(drain)))
        server = uvicorn.Server(uvicorn.Config(self.api, host=self.host, port=self.port, **options))
        application_lifespan = self.api.router.lifespan_context

        @asynccontextmanager
        async def lifespan(api):
            async with application_lifespan(api) as state:
                try:
                    yield state
                finally:
                    # Wait for cancelled requests to release application resources.
                    await asyncio.gather(*server.server_state.tasks, return_exceptions=True)

        self.api.router.lifespan_context = lifespan
        return server

    async def serve(self, app: "Application") -> None:
        """Run a standalone listener in the caller's event loop."""
        with warnings.catch_warnings():
            for pattern in _WEBSOCKET_DEPRECATION_PATTERNS:
                warnings.filterwarnings("ignore", category=DeprecationWarning, message=pattern)
            await self.build_server(app).serve()
