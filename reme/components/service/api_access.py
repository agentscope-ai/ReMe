"""Instance-token authentication for the HTTP API."""

import ipaddress
import secrets
from collections.abc import Sequence

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import BaseRoute, Match
from starlette.types import ASGIApp, Receive, Scope, Send

from ...constants import REME_API_CHALLENGE, REME_API_TOKEN_HEADER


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


class ApiAccess:
    """Guard the API, leaving Studio assets and scoped agent transports to their own handlers."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        token: str,
        host: str,
        routes: Sequence[BaseRoute] = (),
        public_routes: Sequence[BaseRoute] = (),
    ):
        self.app = app
        self.token = token.strip().encode()
        self.bind_host = host.rstrip(".").lower()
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
        if not self.token and not _allows_tokenless_host(self.bind_host, request.url.hostname):
            return 403, "Untrusted Host for tokenless API access"
        origin = request.headers.get("origin")
        fetch_site = request.headers.get("sec-fetch-site")
        if origin and origin not in {
            f"{request.url.scheme}://{request.url.netloc}",
            "https://appassets.androidplatform.net",
        }:
            return 403, "Cross-origin API request"
        if not origin and fetch_site == "cross-site":
            return 403, "Cross-origin API request"
        return None
