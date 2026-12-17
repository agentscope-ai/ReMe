"""Tests for service job registration behavior."""

import asyncio
import json
import os
from unittest.mock import AsyncMock, Mock

import pytest

from reme.jobs import SequentialJob, StreamJob
from reme.services import HttpService, MCPService
from reme.constants import REME_SERVICE_INFO
from reme.core.context import ApplicationContext
from reme.schema import Response


@pytest.fixture(autouse=True)
def _isolate_service_info(monkeypatch):
    """Restore discovery state after service lifespans modify the environment."""
    monkeypatch.setenv(REME_SERVICE_INFO, "")


class _DummyApp:
    def __init__(self, allowlist=None, **jobs):
        self.context = ApplicationContext(service={"jobs": allowlist})
        self.context.jobs.update(jobs)
        self.config = self.context.app_config
        self.events = []

    async def __aenter__(self):
        self.events.append("start")
        return self

    async def __aexit__(self, *args):
        self.events.append("close")


@pytest.mark.parametrize("options", [{"enable_serve": False}, {"enabled": False}])
def test_service_registers_all_enabled_jobs_by_default(options):
    """Omitting service.jobs preserves registration of every service-enabled job."""
    service = MCPService()
    service.add_job = Mock(return_value=True)
    enabled = SequentialJob(name="enabled")
    disabled = SequentialJob(name="disabled", **options)

    service.add_jobs(_DummyApp(enabled=enabled, disabled=disabled))

    service.add_job.assert_called_once_with(enabled)


def test_service_jobs_restricts_registration_to_configured_names():
    """service.jobs acts as a whitelist without overriding enable_serve."""
    service = MCPService()
    service.add_job = Mock(return_value=True)
    selected = SequentialJob(name="selected")
    unselected = SequentialJob(name="unselected")
    disabled = SequentialJob(name="disabled", enable_serve=False)

    service.add_jobs(
        _DummyApp(["selected"], selected=selected, unselected=unselected, disabled=disabled),
    )

    service.add_job.assert_called_once_with(selected)


def test_empty_service_jobs_disables_job_registration():
    """An explicit empty whitelist exposes no jobs."""
    service = MCPService()
    service.add_job = Mock(return_value=True)

    service.add_jobs(_DummyApp([], enabled=SequentialJob(name="enabled")))

    service.add_job.assert_not_called()


def test_mcp_allowlist_cannot_enable_http_only_jobs(tmp_path):
    service = MCPService(transport="stdio", transfer_dir=tmp_path)
    for name in ("custom", "upload"):
        job = SequentialJob(name=name, enable_tool=False)
        app = _DummyApp([name], **{name: job})
        service.build_service(app)
        with pytest.raises(TypeError, match=f"Service does not support job: {name}"):
            service.add_jobs(app)


@pytest.mark.parametrize("options", [{"enable_serve": False}, {"enabled": False}])
def test_explicit_service_jobs_reject_missing_disabled_and_unsupported_jobs(options):
    """An explicit service.jobs list fails instead of starting an incomplete service."""
    missing_service = MCPService()
    with pytest.raises(KeyError, match="missing"):
        missing_service.add_jobs(_DummyApp(["missing"]))

    disabled_service = MCPService()
    with pytest.raises(ValueError, match="disabled"):
        disabled_service.add_jobs(_DummyApp(["disabled"], disabled=SequentialJob(name="disabled", **options)))

    stream_service = MCPService()
    stream_service.add_job = Mock(return_value=False)
    with pytest.raises(TypeError, match="stream"):
        stream_service.add_jobs(_DummyApp(["stream"], stream=StreamJob(name="stream")))


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", [MCPService, HttpService])
@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize("parameters", [None, {}, {"properties": {"query": {"type": "string"}}}])
async def test_mcp_services_list_and_call_jobs_without_explicit_object_schema(service_class, mode, parameters):
    """Optional job schemas must not break discovery or calls in either protocol era."""
    from fastmcp import Client

    service = service_class()
    service.build_service(_DummyApp())

    job = SequentialJob(name="optional_params", parameters=parameters)
    original_parameters = dict(job.parameters)
    assert service.add_job(job) is True
    assert service.add_job(SequentialJob(name="typed_params", parameters={"type": "object"})) is True

    server = service.mcp_server
    async with Client(server, mode=mode) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
        assert set(tools) == {"reme_optional_params", "reme_typed_params"}
        assert tools["reme_optional_params"].input_schema == {"type": "object", **original_parameters}
        assert tools["reme_typed_params"].input_schema == {"type": "object"}
        assert not (await client.call_tool("reme_optional_params", {"query": "hello"})).is_error
        assert not (await client.call_tool("reme_typed_params", {})).is_error

    assert job.parameters == original_parameters


def test_mcp_service_reports_stream_job_skipped():
    """MCPService intentionally does not expose StreamJob tools."""
    service = MCPService()
    service.build_service(_DummyApp())

    job = StreamJob(name="stream")

    assert service.add_job(job) is False


class _RecordingJob:
    """Small callable matching the job contract used by MCPService.add_job."""

    name = "record"
    description = "Record arguments"
    parameters = {"type": "object", "properties": {"query": {"type": "string"}}}

    def __init__(self, response: Response | None = None):
        self.response = response or Response(answer="ok")
        self.calls = []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def test_mcp_service_injects_job_kwargs_and_rejects_conflicts():
    """Configured job arguments are injected exactly once and remain server-owned."""

    async def run():
        service = MCPService(injected_job_kwargs={"tool_context_id": "ctx-1"})
        service.build_service(_DummyApp())
        job = _RecordingJob()
        job.parameters = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "tool_context_id": {"type": "string"},
            },
            "required": ["query", "tool_context_id"],
        }
        assert service.add_job(job) is True
        tool = await service.mcp_server.get_tool(f"reme_{job.name}")
        assert tool is not None
        assert "tool_context_id" not in tool.parameters["properties"]
        assert tool.parameters["required"] == ["query"]

        result = await tool.run({"query": "alpha"})
        assert job.calls == [{"query": "alpha", "tool_context_id": "ctx-1"}]
        assert "ok" in str(result.content)

        with pytest.raises(Exception, match="tool_context_id injected by the MCP server"):
            await tool.run({"query": "alpha", "tool_context_id": "caller"})

    asyncio.run(run())


def test_mcp_service_can_raise_tool_error_for_unsuccessful_response():
    """Configured MCP services translate failed Responses into tool errors."""

    async def run():
        service = MCPService(tool_error_on_failure=True)
        service.build_service(_DummyApp())
        job = _RecordingJob(Response(answer="failed", success=False))
        assert service.add_job(job) is True
        tool = await service.mcp_server.get_tool(f"reme_{job.name}")
        assert tool is not None

        with pytest.raises(Exception, match="failed"):
            await tool.run({})

    asyncio.run(run())


def test_service_lifespan_closes_app_after_error():
    """Application resources close even when serving exits with an exception."""

    async def run():
        app = _DummyApp()
        lifespan = MCPService()._lifespan(app, "127.0.0.1", 0)  # pylint: disable=protected-access
        with pytest.raises(RuntimeError, match="stop"):
            async with lifespan(None):
                raise RuntimeError("stop")
        assert app.events == ["start", "close"]

    asyncio.run(run())


def test_network_services_bind_loopback_by_default():
    """HTTP and network MCP services stay local unless remote access is explicit."""
    assert HttpService().host == "127.0.0.1"
    assert MCPService().host == "127.0.0.1"


def test_network_services_accept_explicit_wildcard_bind():
    """Remote access remains available through explicit service configuration."""
    assert HttpService(host="0.0.0.0").host == "0.0.0.0"
    assert MCPService(host="0.0.0.0").host == "0.0.0.0"
    assert HttpService(host="::").host == "::"
    assert MCPService(host="::").host == "::"


def test_service_lifespan_advertises_loopback_for_wildcard_bind(monkeypatch):
    """In-process clients receive a connectable address, not the wildcard bind address."""
    monkeypatch.delenv(REME_SERVICE_INFO, raising=False)

    async def run():
        app = _DummyApp()
        lifespan = HttpService()._lifespan(app, "0.0.0.0", 8123)  # pylint: disable=protected-access
        async with lifespan(None):
            assert json.loads(os.environ[REME_SERVICE_INFO]) == {"host": "127.0.0.1", "port": 8123}

    asyncio.run(run())
    assert REME_SERVICE_INFO not in os.environ


def test_service_lifespan_advertises_ipv6_loopback_for_ipv6_wildcard(monkeypatch):
    """IPv6 wildcard binds are translated to a connectable in-process address."""
    monkeypatch.delenv(REME_SERVICE_INFO, raising=False)

    async def run():
        app = _DummyApp()
        lifespan = HttpService()._lifespan(app, "::", 8123)  # pylint: disable=protected-access
        async with lifespan(None):
            assert json.loads(os.environ[REME_SERVICE_INFO]) == {"host": "::1", "port": 8123}

    asyncio.run(run())


@pytest.mark.asyncio
async def test_stdio_lifespan_does_not_advertise_a_listener(monkeypatch):
    monkeypatch.delenv(REME_SERVICE_INFO, raising=False)
    app = _DummyApp()
    async with MCPService(transport="stdio")._lifespan(app)(None):
        assert REME_SERVICE_INFO not in os.environ
    assert app.events == ["start", "close"]


def test_allowlist_belongs_to_application_config():
    with pytest.raises(TypeError, match="ApplicationConfig.service.jobs"):
        HttpService(jobs=[])


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["stdio", "sse", "streamable-http"])
async def test_standalone_mcp_uses_custom_path_only_for_streamable_http(transport, monkeypatch):
    from fastmcp import FastMCP

    run = AsyncMock()
    monkeypatch.setattr(FastMCP, "run_async", run)
    await MCPService(transport=transport, mcp_path="/tools").serve(_DummyApp())
    assert run.await_args.kwargs.get("path") == ("/tools" if transport == "streamable-http" else None)


def test_service_registration_respects_a_parent_tool_scope():
    from reme.core.job_scope import service_tool_scope

    service = MCPService()
    service.add_job = Mock(return_value=True)
    app = _DummyApp(read=SequentialJob(name="read"), write=SequentialJob(name="write"))
    with service_tool_scope({"read"}):
        service.add_jobs(app)
    service.add_job.assert_called_once_with(app.context.jobs["read"])
