"""Client selection, remote Job dispatch and command line presentation."""

import json
import re

from ...config.start import connection_config
from ...constants import FILE_TRANSFER_JOBS, MCP_HTTP, SSE_MEDIA_TYPE, normalize_connect_host
from ...daemon.discovery import running_app_config
from ...enumeration import ComponentEnum
from ...utils.execution import decode_job_response
from .output import json_requested, transfer_error, write_response
from .stdin import fill_stdin

_HTTP_OPTIONS = {"host", "port", "timeout", "show_metadata"}
_MCP_OPTIONS = {
    MCP_HTTP: {"host", "port", "timeout", "transport", "mcp_path"},
    "stdio": {"timeout", "transport", "command", "args"},
}
_CLIENT_KWARGS = _HTTP_OPTIONS.union(*_MCP_OPTIONS.values())


def _client_runtime(kwargs: dict):
    """Use the discovered listener directly for built-in clients."""
    if "service" in kwargs:
        raise ValueError("Use host and port to connect to a service")
    preset = kwargs.pop("config", None)
    config = running_app_config(**{key: kwargs[key] for key in ("host", "port") if key in kwargs})
    if config is None:
        config = connection_config({"config": preset} if preset is not None else {})
    else:
        service = config.get("service") or {}
        # The worker owns its Job plugins. Only a custom client needs local registration.
        if (kwargs.get("backend") or service.get("backend") or "http") in ("http", "mcp"):
            return service, None
    from ...plugin import resolve_plugin_runtime

    runtime = resolve_plugin_runtime(config)
    return runtime.config.get("service") or {}, runtime.registry


def call_server(job_name: str, /, **kwargs):
    """Read stdin before starting an event loop so Ctrl+C can interrupt a pipe."""
    service, registry = _client_runtime(kwargs)
    as_json = json_requested(kwargs)
    service_backend = service.get("backend") or "http"
    backend: str = kwargs.pop("backend", None) or service_backend
    explicit = {key: kwargs.pop(key) for key in _CLIENT_KWARGS & kwargs.keys()}
    inherited = service if backend == service_backend else {}
    allowed = _CLIENT_KWARGS
    if backend == "http":
        allowed = _HTTP_OPTIONS
    elif backend == "mcp":
        transport = explicit.get("transport", inherited.get("transport", MCP_HTTP))
        if not isinstance(transport, str) or transport not in _MCP_OPTIONS:
            raise ValueError(f"Unknown MCP transport: {transport!r}")
        allowed = _MCP_OPTIONS[transport]
        if transport == MCP_HTTP and service_backend == "http":
            # Embedded MCP shares the HTTP listener.
            inherited = {k: service[k] for k in ("host", "port", "mcp_path") if k in service}
    if invalid := explicit.keys() - allowed:
        raise ValueError(f"Invalid {backend} client options: {sorted(invalid)}")
    client_kwargs = {k: inherited[k] for k in allowed & inherited.keys()} | explicit

    # Binary transfers share the HTTP listener with streamable MCP. Keep the
    # disk path on this machine even when ordinary jobs use MCP.
    if job_name in FILE_TRANSFER_JOBS and backend == "mcp" and client_kwargs.get("transport", MCP_HTTP) == MCP_HTTP:
        backend = "http"
        client_kwargs = {k: v for k, v in client_kwargs.items() if k in {"host", "port", "timeout"}}
    # Read before asyncio.run installs its SIGINT handler.
    payload = fill_stdin(job_name, kwargs)
    host = normalize_connect_host(client_kwargs.get("host"))
    if (
        registry is None
        and backend == "http"
        and host in ("127.0.0.1", "::1", "localhost")
        and client_kwargs.get("port")
        and job_name not in FILE_TRANSFER_JOBS
        and job_name != "list"
        and re.fullmatch(r"[a-zA-Z0-9_-]+", job_name)
    ):
        return _local_http(host, client_kwargs, job_name, payload, as_json)
    if registry is None:
        from ...core.registry import R

        registry = R
    client_cls = registry.get(ComponentEnum.CLIENT, backend)
    if client_cls is None:
        raise ValueError(f"Unknown client backend: {backend!r}")
    import asyncio

    asyncio.run(_send_request(client_cls, client_kwargs, backend, job_name, payload, as_json))


def _print_local_stream(response):
    # Keep blocking reads outside an event loop so Ctrl+C interrupts even an idle stream.
    from ...components.client.base import display_chunk
    from ...components.client.http import event_chunk
    from ...enumeration import ChunkEnum

    blocks = {}
    for line in response:
        chunk = event_chunk(line.decode())
        if chunk is None:
            continue
        text = display_chunk(chunk, blocks)
        if text is not None:
            print(text, end="", flush=True)
        if chunk.chunk_type == ChunkEnum.DONE:
            print()
            return
    raise RuntimeError("Stream ended without DONE")


def _local_http(host, options, job_name, payload, as_json):
    from ...components.client.loopback import local_response

    try:
        with local_response(host, options["port"], job_name, payload, options.get("timeout", 3600.0)) as response:
            if response.headers.get_content_type() == SSE_MEDIA_TYPE:
                _print_local_stream(response)
            else:
                write_response(
                    decode_job_response(response.read()),
                    show_metadata=options.get("show_metadata", False),
                    as_json=as_json,
                )
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


async def _send_request(client_cls, client_kwargs, backend, job_name, payload, as_json):
    import httpx
    from ...components.client.base import display_chunks
    from ...components.client.http import HttpClient, event_chunks
    from ...components.client.mcp import MCPClient
    from ...schema.file_system_error import FileSystemError

    try:
        async with client_cls(**client_kwargs) as client:
            if job_name in FILE_TRANSFER_JOBS and backend == "http":
                result = await getattr(client, job_name)(**payload)
                print(json.dumps(result, ensure_ascii=False))
                return
            if client_cls is HttpClient and job_name != "list":
                async with client.job_response(job_name, payload) as response:
                    if response.headers.get("content-type", "").startswith(SSE_MEDIA_TYPE):
                        async for text in display_chunks(event_chunks(response.aiter_lines())):
                            print(text, end="", flush=True)
                        print()
                    else:
                        write_response(
                            decode_job_response(await response.aread()),
                            show_metadata=client_kwargs.get("show_metadata", False),
                            as_json=as_json,
                        )
                return
            if client_cls is MCPClient and job_name != "list":
                from ...core.job_scope import tool_name

                result = await client.call_tool_result(tool_name(job_name), payload)
                text = client.extract_text(result)
                if as_json:
                    print(result.model_dump_json(by_alias=True))
                elif result.is_error:
                    raise SystemExit(text or "MCP tool failed")
                else:
                    print(text, end="")
                if result.is_error:
                    raise SystemExit(1)
                return
            async for chunk in client.call_job(job_name, payload):
                print(chunk, end="", flush=True)
            print()
    except (FileSystemError, OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        raise SystemExit(transfer_error(exc) if job_name in FILE_TRANSFER_JOBS else str(exc)) from None
