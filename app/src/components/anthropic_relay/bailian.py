"""Anthropic Messages relay for Bailian's server-side search tools."""

import json
import re
import secrets
from functools import cached_property

import httpx
from pydantic import field_validator
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from ...core.registry import register
from ...schema.config import Settings
from ...utils.network import client_url
from .base import BaseAnthropicRelay

_HOP_HEADERS = {
    b"connection",
    b"keep-alive",
    b"proxy-authenticate",
    b"proxy-authorization",
    b"proxy-connection",
    b"te",
    b"trailer",
    b"transfer-encoding",
    b"upgrade",
}
_BILLING_PREFIX = "x-anthropic-billing-header:"
_ENTRYPOINT = re.compile(r"\bcc_entrypoint=[^;\s]*")


def _end_to_end_headers(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    headers = [(name.lower(), value) for name, value in headers]
    connection = {
        item.strip().lower() for name, value in headers if name == b"connection" for item in value.split(b",")
    }
    excluded = _HOP_HEADERS | connection
    return [(name, value) for name, value in headers if name not in excluded]


def _search_request(body: bytes) -> bytes:
    """Set the Bailian entrypoint for a hosted search while preserving prompt blocks."""
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError):
        return body
    tools = payload.get("tools") if isinstance(payload, dict) else None
    if not isinstance(tools, list) or not any(
        isinstance(tool, dict)
        and tool.get("name") == "web_search"
        and str(tool.get("type", "")).startswith("web_search_")
        for tool in tools
    ):
        return body

    system = payload.get("system")
    if system is not None and not isinstance(system, (str, list)):
        return body
    payload["system"] = bailian_search_system(system)
    return json.dumps(payload, ensure_ascii=False).encode()


def bailian_search_system(system: str | list | None) -> list:
    """Preserve system blocks and supply Bailian's hosted-search entrypoint."""
    if isinstance(system, str):
        system = [{"type": "text", "text": system}]
    elif system is None:
        system = []

    for block in system:
        text = block.get("text") if isinstance(block, dict) else None
        if isinstance(text, str) and text.startswith(_BILLING_PREFIX):
            if _ENTRYPOINT.search(text):
                block["text"] = _ENTRYPOINT.sub("cc_entrypoint=cli", text, count=1)
            else:
                text = text.rstrip()
                separator = " " if text.endswith((":", ";")) else "; "
                block["text"] = f"{text}{separator}cc_entrypoint=cli;"
            break
    else:
        system.insert(0, {"type": "text", "text": f"{_BILLING_PREFIX} cc_entrypoint=cli;"})
    return system


class RelaySettings(Settings):
    base_url: str

    @field_validator("base_url")
    @classmethod
    def upstream(cls, value):
        url = httpx.URL(value.rstrip("/"))
        if url.scheme not in {"http", "https"} or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("Anthropic relay base_url must be an HTTP(S) base URL without credentials or query")
        return value.rstrip("/")


@register("bailian")
class BailianAnthropicRelay(BaseAnthropicRelay):
    """Forward Claude Code requests to a fixed upstream and enable hosted WebSearch."""

    settings_model = RelaySettings

    def _init(self) -> None:
        self._upstream = httpx.URL(self.settings.base_url)
        self._endpoint: str | None = None
        self._client: httpx.AsyncClient | None = None

    @cached_property
    def _path(self):
        # The graph attaches the application after constructing the component.
        return f"/_{self.paths.app_name}/anthropic/{secrets.token_urlsafe(24)}"

    @property
    def endpoint(self):
        return self._endpoint

    @property
    def upstream(self):
        return str(self._upstream)

    def bind_endpoint(self, host: str, port: int, *, tls: bool) -> str:
        self._endpoint = client_url(host, port, tls=tls) + self._path
        return self._path

    async def _start(self):
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30, read=300))

    async def _close(self):
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        client = self._client
        if client is None:
            await Response(status_code=503)(scope, receive, send)
            return
        prefix = self._path.encode()
        raw_path = scope["raw_path"]
        if not raw_path.startswith(prefix + b"/"):
            await Response(status_code=404)(scope, receive, send)
            return

        request = Request(scope, receive)
        path = raw_path[len(prefix) :]
        query = scope["query_string"]
        target = self._upstream.raw_path.rstrip(b"/") + path
        url = self._upstream.copy_with(raw_path=target + (b"?" + query if query else b""))
        headers = [
            (key, value)
            for key, value in _end_to_end_headers(scope["headers"])
            if key not in {b"host", b"content-length"}
        ]
        body = await request.body()
        if request.method == "POST" and path == b"/v1/messages" and not request.headers.get("content-encoding"):
            body = _search_request(body)
        try:
            upstream = await client.send(
                httpx.Request(request.method, url, headers=headers, content=body),
                stream=True,
            )
        except httpx.RequestError:
            await JSONResponse(
                {"type": "error", "error": {"type": "api_error", "message": "Bailian relay could not reach upstream"}},
                status_code=502,
            )(scope, receive, send)
            return
        try:
            response = StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code)
            response.raw_headers = _end_to_end_headers(upstream.headers.raw)
            await response(scope, receive, send)
        finally:
            await upstream.aclose()
