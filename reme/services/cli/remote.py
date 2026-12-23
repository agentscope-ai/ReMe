"""Client selection, remote Job dispatch and command line presentation."""

import json
import re

from ...config.start import connection_config
from ...constants import FILE_TRANSFER_JOBS, SSE_MEDIA_TYPE, normalize_connect_host
from ...daemon.discovery import running_app_config
from ...enumeration import ComponentEnum
from .output import json_requested, transfer_error, write_response
from .stdin import fill_stdin

_CLIENT_KWARGS = {"host", "port", "timeout", "transport", "mcp_path", "command", "args", "show_metadata"}


def _cli_help(text: str, aliases: dict[str, str]) -> str:
    """Annotate only the Job headings returned by the service for this caller."""
    by_job: dict[str, list[str]] = {}
    for alias, job in aliases.items():
        by_job.setdefault(job, []).append(alias)

    def heading(match: re.Match) -> str:
        names = by_job.get(match[1])
        if not names:
            return match[0]
        shortcuts = ", ".join(f"`{name}`" for name in names)
        return f"🛠️ {shortcuts} (`{match[1]}`)"

    return re.sub(r"^🛠️ `([^`\n]+)`(?= — )", heading, text, flags=re.MULTILINE)


def _resolve_clients(config, *, discovered):
    """Worker arguments already contain validated service settings and aliases."""
    if discovered and config.get("plugins", []) == []:
        return config["service"], None
    from ...plugin import resolve_plugin_runtime
    from ...schema import ServiceConfig

    runtime = resolve_plugin_runtime(config)
    service = runtime.config.get("service") or {}
    aliases = ServiceConfig.model_validate(service).cli_aliases
    return {**service, "cli_aliases": aliases}, runtime.registry


def _client_runtime(kwargs: dict):
    """Select a matching worker before resolving its plugins, aliases and client settings."""
    fallback = {}
    if isinstance(kwargs.get("config"), str):
        fallback["config"] = kwargs.pop("config")
    if isinstance(kwargs.get("service"), dict):
        fallback["service"] = kwargs.pop("service")

    overrides = fallback.get("service", {})
    target = {key: source[key] for source in (overrides, kwargs) for key in ("host", "port") if key in source}
    config = running_app_config(**target)
    discovered = bool(config and not overrides and config.get("service", {}).get("backend") == "http")
    if config is None:
        config = connection_config(fallback)
    elif overrides:
        from ...config import deep_merge_config

        config = deep_merge_config(config, {"service": overrides})
    return _resolve_clients(config, discovered=discovered)


def call_server(job_name: str, /, **kwargs):
    """Read stdin before starting an event loop so Ctrl+C can interrupt a pipe."""
    service, registry = _client_runtime(kwargs)
    aliases = service.get("cli_aliases", {})
    as_json = json_requested(kwargs)
    job_name = aliases.get(job_name, job_name)
    if job_name == "help" and isinstance(kwargs.get("job"), str):
        kwargs["job"] = aliases.get(kwargs["job"], kwargs["job"])
    service_backend = service.get("backend") or "http"
    backend: str = kwargs.pop("backend", None) or service_backend
    if backend == service_backend:
        client_kwargs = {
            k: service[k] for k in _CLIENT_KWARGS if k in service and (k != "mcp_path" or backend == "mcp")
        }
    elif (
        backend == "mcp"
        and service_backend == "http"
        and kwargs.get("transport", "streamable-http") == "streamable-http"
    ):
        # Embedded MCP shares this HTTP listener. Other transports have their own address.
        client_kwargs = {k: service[k] for k in ("host", "port", "mcp_path") if k in service}
        client_kwargs["transport"] = "streamable-http"
    else:
        client_kwargs = {}
    client_kwargs.update({key: kwargs.pop(key) for key in list(kwargs) if key in _CLIENT_KWARGS})

    # Binary transfers share the HTTP listener with streamable MCP. Keep the
    # disk path on this machine even when ordinary jobs use MCP.
    if job_name in FILE_TRANSFER_JOBS and backend == "mcp" and client_kwargs.get("transport") != "stdio":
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
        return _local_http(host, client_kwargs, job_name, payload, aliases, as_json)
    if registry is None:
        from ...core.registry import R

        registry = R
    client_cls = registry.get(ComponentEnum.CLIENT, backend)
    if client_cls is None:
        raise ValueError(f"Unknown client backend: {backend!r}")
    import asyncio

    asyncio.run(_send_request(client_cls, client_kwargs, backend, job_name, payload, aliases, as_json))


def _print_response(result, job_name, aliases, options, as_json):
    if job_name == "help" and aliases and not as_json and isinstance(result.get("answer"), str):
        result["answer"] = _cli_help(result["answer"], aliases)
    write_response(result, show_metadata=options.get("show_metadata", False), as_json=as_json)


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
        if chunk.done or chunk.chunk_type == ChunkEnum.DONE:
            print()
            return
    raise RuntimeError("Stream ended without DONE")


def _local_http(host, options, job_name, payload, aliases, as_json):
    from ...components.client.loopback import local_response

    try:
        with local_response(host, options["port"], job_name, payload, options.get("timeout", 3600.0)) as response:
            if response.headers.get_content_type() == SSE_MEDIA_TYPE:
                _print_local_stream(response)
            else:
                _print_response(json.load(response), job_name, aliases, options, as_json)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


async def _send_request(client_cls, client_kwargs, backend, job_name, payload, aliases, as_json):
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
                        _print_response(json.loads(await response.aread()), job_name, aliases, client_kwargs, as_json)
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
                    print(_cli_help(text, aliases) if job_name == "help" else text, end="")
                if result.is_error:
                    raise SystemExit(1)
                return
            async for chunk in client.call_job(job_name, payload):
                if job_name == "help" and aliases:
                    chunk = _cli_help(chunk, aliases)
                print(chunk, end="", flush=True)
            print()
    except (FileSystemError, OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        raise SystemExit(transfer_error(exc) if job_name in FILE_TRANSFER_JOBS else str(exc)) from None
