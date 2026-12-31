"""Exercise connection failures without contacting data providers."""

from unittest.mock import AsyncMock

import httpx
import pytest
from reme_auto_finance.sources import http

pytestmark = pytest.mark.asyncio


async def test_only_transient_errors_are_retried(monkeypatch):
    request = AsyncMock(
        side_effect=[httpx.ConnectError("offline"), httpx.Response(503), httpx.Response(200, content=b"ok")]
    )
    monkeypatch.setattr(httpx.AsyncClient, "get", request)
    monkeypatch.setattr(http.asyncio, "sleep", AsyncMock())
    url = "https://example.org/feed"
    assert await http.get(url, raw=True) == b"ok"
    assert request.await_count == 3

    request.side_effect = httpx.ReadTimeout("timeout")
    with pytest.raises(httpx.ReadTimeout):
        await http.get(url)
    assert request.await_count == 6

    request.side_effect = [httpx.Response(401), httpx.Response(200, content=b"invalid")]
    with pytest.raises(ValueError, match="401"):
        await http.get(url)
    with pytest.raises(ValueError):
        await http.get(url)
    assert request.await_count == 8
