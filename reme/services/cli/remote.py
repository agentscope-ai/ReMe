"""Client selection, remote Job dispatch and command line presentation."""

import json
import re

from ...components.client.transfer import TransferError
from ...config.start import connection_config
from ...constants import FILE_TRANSFER_JOBS
from ...daemon.discovery import running_app_config
from ...enumeration import ComponentEnum
from ...plugin import resolve_plugin_runtime
from ...schema import ServiceConfig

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


async def call_server(job_name: str, /, **kwargs):
    """Prefer a running listener over disk defaults, then apply explicit overrides."""
    resolve_kwargs = {}
    if isinstance(kwargs.get("config"), str):
        resolve_kwargs["config"] = kwargs.pop("config")
    if isinstance(kwargs.get("service"), dict):
        resolve_kwargs["service"] = kwargs.pop("service")

    app_config = running_app_config()
    if app_config is None:
        app_config = connection_config(resolve_kwargs)
    runtime = resolve_plugin_runtime(app_config)
    app_config = runtime.config
    service = app_config.get("service")
    service = service if isinstance(service, dict) else {}

    aliases = ServiceConfig.model_validate(service).cli_aliases
    job_name = aliases.get(job_name, job_name)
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
    client_cls = runtime.registry.get(ComponentEnum.CLIENT, backend)
    if client_cls is None:
        raise ValueError(f"Unknown client backend: {backend!r}")
    async with client_cls(**client_kwargs) as client:
        if job_name in FILE_TRANSFER_JOBS and backend == "http":
            try:
                result = await getattr(client, job_name)(**kwargs)
            except TransferError as exc:
                raise SystemExit(str(exc)) from None
            print(json.dumps(result, ensure_ascii=False))
            return
        async for chunk in client.call_job(job_name, kwargs):
            if job_name == "help" and aliases:
                chunk = _cli_help(chunk, aliases)
            print(chunk, end="", flush=True)
        print()
