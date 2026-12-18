"""Tests for service job registration behavior."""

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reme.components.job import BaseJob, StreamJob
from reme.components.service import HttpService, MCPService
from reme.constants import REME_SERVICE_INFO
from reme.schema import Request, Response


@pytest.fixture(autouse=True)
def _isolate_service_info(monkeypatch):
    """Restore discovery state after service lifespans modify the environment."""
    monkeypatch.setenv(REME_SERVICE_INFO, "")


def _dummy_app():
    """Minimal object needed by MCPService.build_service."""

    async def start():
        return None

    async def close():
        return None

    return SimpleNamespace(
        config=SimpleNamespace(app_name="test"),
        context=SimpleNamespace(metadata={}),
        start=start,
        close=close,
    )


def _app_with_jobs(**jobs):
    """Minimal object needed by BaseService.add_jobs."""
    return SimpleNamespace(context=SimpleNamespace(jobs=jobs))


@pytest.mark.parametrize("options", [{"enable_serve": False}, {"enabled": False}])
def test_service_registers_all_enabled_jobs_by_default(options):
    """Omitting service.jobs preserves registration of every service-enabled job."""
    service = MCPService()
    service.add_job = Mock(return_value=True)
    enabled = BaseJob(name="enabled")
    disabled = BaseJob(name="disabled", **options)

    service.add_jobs(_app_with_jobs(enabled=enabled, disabled=disabled))

    service.add_job.assert_called_once_with(enabled)


def test_service_jobs_restricts_registration_to_configured_names():
    """service.jobs acts as a whitelist without overriding enable_serve."""
    service = MCPService(jobs=["selected"])
    service.add_job = Mock(return_value=True)
    selected = BaseJob(name="selected")
    unselected = BaseJob(name="unselected")
    disabled = BaseJob(name="disabled", enable_serve=False)

    service.add_jobs(
        _app_with_jobs(selected=selected, unselected=unselected, disabled=disabled),
    )

    service.add_job.assert_called_once_with(selected)


def test_empty_service_jobs_disables_job_registration():
    """An explicit empty whitelist exposes no jobs."""
    service = MCPService(jobs=[])
    service.add_job = Mock(return_value=True)

    service.add_jobs(_app_with_jobs(enabled=BaseJob(name="enabled")))

    service.add_job.assert_not_called()


@pytest.mark.parametrize("options", [{"enable_serve": False}, {"enabled": False}])
def test_explicit_service_jobs_reject_missing_disabled_and_unsupported_jobs(options):
    """An explicit service.jobs list fails instead of starting an incomplete service."""
    missing_service = MCPService(jobs=["missing"])
    with pytest.raises(KeyError, match="missing"):
        missing_service.add_jobs(_app_with_jobs())

    disabled_service = MCPService(jobs=["disabled"])
    with pytest.raises(ValueError, match="disabled"):
        disabled_service.add_jobs(_app_with_jobs(disabled=BaseJob(name="disabled", **options)))

    stream_service = MCPService(jobs=["stream"])
    stream_service.add_job = Mock(return_value=False)
    with pytest.raises(TypeError, match="stream"):
        stream_service.add_jobs(_app_with_jobs(stream=StreamJob(name="stream")))


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", [MCPService, HttpService])
@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize("parameters", [None, {}, {"properties": {"query": {"type": "string"}}}])
async def test_mcp_services_list_and_call_jobs_without_explicit_object_schema(service_class, mode, parameters):
    """Optional job schemas must not break discovery or calls in either protocol era."""
    from fastmcp import Client

    service = service_class()
    service.build_service(_dummy_app())

    job = BaseJob(name="optional_params", parameters=parameters)
    original_parameters = dict(job.parameters)
    assert service.add_job(job) is True
    assert service.add_job(BaseJob(name="typed_params", parameters={"type": "object"})) is True

    server = service.service if isinstance(service, MCPService) else service.mcp_server
    async with Client(server, mode=mode) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
        assert set(tools) == {"optional_params", "typed_params"}
        assert tools[job.name].input_schema == {"type": "object", **original_parameters}
        assert tools["typed_params"].input_schema == {"type": "object"}
        assert not (await client.call_tool(job.name, {"query": "hello"})).is_error
        assert not (await client.call_tool("typed_params", {})).is_error

    assert job.parameters == original_parameters


@pytest.mark.asyncio
async def test_create_chat_session_advertises_conditional_rotation():
    """MCP clients can describe both unconditional and guarded session rotation."""
    from fastmcp import Client
    from jsonschema import Draft202012Validator
    from reme.config import resolve_app_config

    name = "create_chat_session"
    jobs = resolve_app_config(config="proactive", log_config=False)["jobs"]
    service = MCPService()
    service.build_service(_dummy_app())
    service.add_job(BaseJob(name=name, **jobs[name]))
    async with Client(service.service) as client:
        (tool,) = await client.list_tools()
    schema = Draft202012Validator(tool.input_schema)
    assert schema.is_valid({})
    assert schema.is_valid({"expected_session_id": None})
    assert schema.is_valid({"expected_session_id": "session_1-A"})
    assert schema.is_valid({"expected_session_id": "x" * 128})
    for invalid in ("", "bad/id", "x" * 129, 42):
        assert not schema.is_valid({"expected_session_id": invalid})
    assert not schema.is_valid({"session_id": "other"})


def test_mcp_service_reports_stream_job_skipped():
    """MCPService intentionally does not expose StreamJob tools."""
    service = MCPService()
    service.build_service(_dummy_app())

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
        service.build_service(_dummy_app())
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
        tool = await service.service.get_tool(job.name)
        assert tool is not None
        assert "tool_context_id" not in tool.parameters["properties"]
        assert tool.parameters["required"] == ["query"]

        result = await tool.run({"query": "alpha"})
        assert job.calls == [{"query": "alpha", "tool_context_id": "ctx-1"}]
        assert "ok" in str(result.content)

        with pytest.raises(Exception, match="tool_context_id injected by the MCP server"):
            await tool.run({"query": "alpha", "tool_context_id": "caller"})
        with pytest.raises(Exception, match="_trusted_session_id is reserved for internal job calls"):
            await tool.run({"query": "alpha", "_trusted_session_id": "forged"})

    asyncio.run(run())


def test_mcp_service_can_raise_tool_error_for_unsuccessful_response():
    """Configured MCP services translate failed Responses into tool errors."""

    async def run():
        service = MCPService(tool_error_on_failure=True)
        service.build_service(_dummy_app())
        job = _RecordingJob(Response(answer="failed", success=False))
        assert service.add_job(job) is True
        tool = await service.service.get_tool(job.name)
        assert tool is not None

        with pytest.raises(Exception, match="failed"):
            await tool.run({})

    asyncio.run(run())


def test_service_lifespan_closes_app_after_error():
    """Application resources close even when serving exits with an exception."""

    async def run():
        events = []

        async def start():
            events.append("start")

        async def close():
            events.append("close")

        app = SimpleNamespace(start=start, close=close)
        lifespan = MCPService()._lifespan(app, "127.0.0.1", 0)  # pylint: disable=protected-access
        with pytest.raises(RuntimeError, match="stop"):
            async with lifespan(None):
                raise RuntimeError("stop")
        assert events == ["start", "close"]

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
        app = _dummy_app()
        lifespan = HttpService()._lifespan(app, "0.0.0.0", 8123)  # pylint: disable=protected-access
        async with lifespan(None):
            assert json.loads(os.environ[REME_SERVICE_INFO]) == {"host": "127.0.0.1", "port": 8123}

    asyncio.run(run())


def test_service_lifespan_advertises_ipv6_loopback_for_ipv6_wildcard(monkeypatch):
    """IPv6 wildcard binds are translated to a connectable in-process address."""
    monkeypatch.delenv(REME_SERVICE_INFO, raising=False)

    async def run():
        app = _dummy_app()
        lifespan = HttpService()._lifespan(app, "::", 8123)  # pylint: disable=protected-access
        async with lifespan(None):
            assert json.loads(os.environ[REME_SERVICE_INFO]) == {"host": "::1", "port": 8123}

    asyncio.run(run())


def test_http_request_rejects_internal_trusted_session_id():
    """External HTTP payloads cannot forge AutoMemory's server-owned binding."""
    with pytest.raises(ValueError, match="reserved for internal job calls"):
        Request.model_validate({"_trusted_session_id": "forged-session"})
