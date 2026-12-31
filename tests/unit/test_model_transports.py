"""Check ownership at the TCP connection boundary without contacting providers."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest


@pytest.mark.parametrize("provider", ["dashscope", "deepseek", "moonshot", "ollama", "openai", "anthropic"])
@pytest.mark.parametrize("owned", [True, False])
async def test_model_connection_lifetime(make_app, monkeypatch, provider, owned):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    disconnected = asyncio.Event()

    async def serve(reader, writer):
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK")
            await writer.drain()
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
            disconnected.set()

    credential = {} if provider == "ollama" else {"api_key": "test"}
    options = {"backend": provider, "settings": {"model": "test", "credential": credential}}
    app = make_app("default_as", components={"as_llm": {"probe": options}})
    async with app:
        llm = await app.component("as_llm", "probe")
        assert llm._model is None
    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        async with app:
            if not owned:
                llm.model = SimpleNamespace(client=httpx.AsyncClient(trust_env=False))
            model = llm.model
            transport = getattr(model.client, "_client", model.client)
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            assert (await transport.get(url, timeout=3)).text == "OK"
            assert not disconnected.is_set()
        await app.close()
        try:
            assert transport.is_closed is owned
            if owned:
                await asyncio.wait_for(disconnected.wait(), 2)
            else:
                assert not disconnected.is_set()
            async with app:
                assert (llm.model is model) is not owned
        finally:
            await transport.aclose()
            await asyncio.wait_for(disconnected.wait(), 2)


async def test_failed_start_closes_only_owned_client(monkeypatch):
    from reme_app.components.as_llm.dashscope import DashScopeAsLLM

    async with httpx.AsyncClient() as shared:
        for owned in (True, False):
            options = {} if owned else {"http_client": shared}
            llm = DashScopeAsLLM(
                settings={"model": "test", "credential": {"api_key": "test"}, "client_kwargs": options}
            )
            client = llm.model.client

            async def fail():
                raise RuntimeError("model startup")

            monkeypatch.setattr(llm, "_start", fail)
            with pytest.raises(RuntimeError, match="model startup"):
                await llm.start()
            assert llm._model is None and client.is_closed() is owned
            assert not shared.is_closed
