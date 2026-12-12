"""Instance-token authentication for the HTTP API."""

from hashlib import sha256
import ipaddress
import secrets
from collections.abc import Sequence
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import BaseRoute, Match
from starlette.types import ASGIApp, Receive, Scope, Send

from ...constants import REME_API_CHALLENGE, REME_API_TOKEN_HEADER, REME_WORKSPACE_HEADER
from ...schema.launch import is_public_url


def _allows_tokenless_host(bind_host: str, hostname: str | None) -> bool:
    """Accept an explicit listener name or an IP address appropriate for its bind."""
    if not hostname:
        return False
    hostname = hostname.rstrip(".").lower()
    if hostname in {"localhost", bind_host}:
        return True
    try:
        address = ipaddress.ip_address(hostname)
        if address.is_loopback:
            return True
        listener = ipaddress.ip_address(bind_host)
        return listener.is_unspecified or listener == address
    except ValueError:
        return False


def validate_python_listener(app, host, token):
    if token.strip() or host.rstrip(".").lower() == "localhost":
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    for job in app.context.jobs.values():
        if not job.enabled:
            continue
        for step in job.step_configs:
            backend = step.get("backend") if isinstance(step, dict) else step.backend
            if backend == "fs_python_step":
                raise ValueError("Set REME_API_TOKEN before enabling a Python Job on a network listener")


class ApiAccess:
    """Guard the API, leaving Studio assets and scoped agent transports to their own handlers."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        token: str,
        host: str,
        workspace: str | None = None,
        public_origins: Sequence[str] = (),
        routes: Sequence[BaseRoute] = (),
        public_routes: Sequence[BaseRoute] = (),
    ):
        self.app = app
        self.token = token.strip().encode()
        self.workspace = sha256(workspace.encode()).hexdigest() if workspace else None
        self.bind_host = host.rstrip(".").lower()
        for origin in public_origins:
            if (
                not is_public_url(origin)
                or not origin.startswith("https://")
                or urlsplit(origin).path
                or "\\" in origin
            ):
                raise ValueError("public_origins must contain HTTPS origins without paths")
        self.public_origins = set(public_origins)
        self.public_hosts = {urlsplit(origin).hostname for origin in public_origins}
        self.routes = routes
        self.public_routes = public_routes

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] == "http":
            request = Request(scope)
            denial = self._denial(request)
            if denial and not self._public_route(scope):
                status, detail = denial
                headers = {"WWW-Authenticate": REME_API_CHALLENGE} if status == 401 else None
                await JSONResponse({"detail": detail}, status_code=status, headers=headers)(scope, receive, send)
                return
        await self.app(scope, receive, send)

    def _public_route(self, scope: Scope) -> bool:
        # Honor route ordering: the Studio GET fallback must never shadow a real API route.
        for route in self.routes:
            if route.matches(scope)[0] is Match.FULL:
                return any(route is public for public in self.public_routes)
        return False

    def _denial(self, request: Request) -> tuple[int, str] | None:
        if self.token and not secrets.compare_digest(
            self.token,
            request.headers.get(REME_API_TOKEN_HEADER, "").encode(),
        ):
            return 401, "ReMe API token required"
        if (
            not self.token
            and request.url.hostname not in self.public_hosts
            and not _allows_tokenless_host(self.bind_host, request.url.hostname)
        ):
            return 403, "Untrusted Host for tokenless API access"
        origin = request.headers.get("origin")
        fetch_site = request.headers.get("sec-fetch-site")
        if origin and origin not in {
            *self.public_origins,
            f"{request.url.scheme}://{request.url.netloc}",
            "https://appassets.androidplatform.net",
        }:
            return 403, "Cross-origin API request"
        if not origin and fetch_site == "cross-site":
            return 403, "Cross-origin API request"
        expected = request.headers.get(REME_WORKSPACE_HEADER)
        if expected is not None and expected != self.workspace:
            return 409, "ReMe workspace changed"
        return None
