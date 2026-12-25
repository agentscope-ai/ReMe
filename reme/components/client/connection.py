"""Shared connection settings for ReMe clients and advertised service URLs."""

import json
import os

from ...constants import (
    REME_API_TOKEN,
    REME_API_TOKEN_HEADER,
    REME_DEFAULT_HOST,
    REME_DEFAULT_PORT,
    REME_SERVICE_INFO,
    connect_address,
    normalize_connect_host,
)


def resolve_service_address(host: str | None, port: int | None) -> tuple[str, int]:
    """Use the published address for missing fields and defaults only when unpublished."""
    default_host, default_port = REME_DEFAULT_HOST, REME_DEFAULT_PORT
    if (host is None or port is None) and (raw := os.getenv(REME_SERVICE_INFO)):
        try:
            default_host, default_port = connect_address(**json.loads(raw))
        except (TypeError, ValueError):
            raise ValueError(f"Invalid {REME_SERVICE_INFO}") from None
    return connect_address(
        default_host if host is None else host,
        default_port if port is None else port,
    )


def service_url(host: str, port: int, path: str = "") -> str:
    """Build the advertised service URL, bracketing IPv6 literals such as ``::1``."""
    from httpx import URL

    return str(URL(scheme="http", host=normalize_connect_host(host), port=port, path=path))


def api_token_headers() -> dict[str, str]:
    """Request headers for a client of the configured ReMe instance."""
    token = os.getenv(REME_API_TOKEN, "").strip()
    return {REME_API_TOKEN_HEADER: token} if token else {}
