"""ReMe memory management application entry point."""

import asyncio
import json
import os
import sys
from collections.abc import Sequence

from .config import load_env, parse_action, parse_kwargs, resolve_app_config
from .config.start import (
    SERVICE_CONFIG_SECTIONS,
    prepare_start_config,
    prepare_start_connection,
)
from .constants import (
    REME_API_TOKEN,
    REME_DEFAULT_HOST,
    REME_DEFAULT_PORT,
    normalize_connect_host,
)
from .core.application import Application
from .daemon.discovery import find_reme, locate_reme, running_app_config
from .enumeration import ComponentEnum
from .plugin import resolve_plugin_runtime

_CLIENT_KWARGS = {"host", "port", "timeout", "transport", "command", "args", "show_metadata"}


def _parse_cli_invocation(argv: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """Parse only the grammar shared by every CLI command family."""
    if not argv:
        raise ValueError("No arguments provided")
    return parse_action(argv[0]), tuple(argv[1:])


async def call_server(job_name: str, /, **kwargs):
    """Call the running server with a client matching its *actual* service config.

    The client backend and its transport/host/port are taken from the running
    ``reme start`` process — its start args replayed through the same
    ``resolve_app_config`` the server used — so a bare ``reme <action>`` reaches
    the server however it was actually started (``http`` REST or ``mcp``
    streamable-http / sse / stdio), including ``service.*`` overrides that never
    touched the on-disk config file. Falls back to local config resolution when
    no running config can be replayed. Explicit ``backend=`` / ``transport=`` / ``host=`` /
    ``port=`` kwargs still win and never leak into the tool payload.
    """
    # config-selecting keys steer client construction; they are not tool args.
    resolve_kwargs = {}
    if isinstance(kwargs.get("config"), str):
        resolve_kwargs["config"] = kwargs.pop("config")
    if isinstance(kwargs.get("service"), dict):
        resolve_kwargs["service"] = kwargs.pop("service")

    app_config = running_app_config()
    if app_config is None:
        app_config = resolve_app_config(log_config=False, _sections=SERVICE_CONFIG_SECTIONS, **resolve_kwargs)
    runtime = resolve_plugin_runtime(app_config)
    app_config = runtime.config
    service = app_config.get("service")
    service = service if isinstance(service, dict) else {}

    service_backend = service.get("backend") or "http"
    backend: str = kwargs.pop("backend", None) or service_backend
    # Seed client kwargs from the service config only when we are actually using
    # that service's backend — transport/host/port are backend-specific, so an
    # explicit backend override must not inherit the other backend's settings.
    seed = service if backend == service_backend else {}
    client_kwargs = {k: seed[k] for k in _CLIENT_KWARGS if k in seed}
    client_kwargs.update({key: kwargs.pop(key) for key in list(kwargs) if key in _CLIENT_KWARGS})

    client_cls = runtime.registry.get(ComponentEnum.CLIENT, backend)
    if client_cls is None:
        raise ValueError(f"Unknown client backend: {backend!r}")
    async with client_cls(**client_kwargs) as client:
        if job_name in {"upload", "download"}:
            from .components.client.http import HttpClient
            from .components.client.transfer import TransferError, transfer

            if not isinstance(client, HttpClient):
                raise ValueError("File transfers require an HTTP connection")
            try:
                result = await transfer(job_name, client=client.client, **kwargs)
            except TransferError as exc:
                raise SystemExit(str(exc)) from None
            print(json.dumps(result, ensure_ascii=False))
            return
        async for chunk in client.call_job(job_name, kwargs):
            print(chunk, end="", flush=True)
        print()


def _run_plugin_command(argv: Sequence[str]) -> None:
    """Run local package management without initializing the application."""
    from .plugin.cli import plugin_cli

    status = plugin_cli(argv)
    if status:
        raise SystemExit(status)


def precheck_start(svc_config: dict | None) -> bool:
    """Pre-flight check for `start`: False if reme is up, exits 1 on port conflict."""
    host = (svc_config or {}).get("host") or REME_DEFAULT_HOST
    port = (svc_config or {}).get("port") or REME_DEFAULT_PORT
    port = int(port)
    status = asyncio.run(find_reme(host, port))
    if status == "reme":
        print(f"reme already running at {normalize_connect_host(host)}:{port}")
        return False
    if status == "occupied":
        print(
            f"port {port} occupied. Start on another port: reme start service.port=<other_port>",
            file=sys.stderr,
        )
        sys.exit(1)
    return True


def cli_find_reme() -> None:
    """Handle `reme find_reme`: print HOST/PORT/PID or a hint to start reme."""
    found = asyncio.run(locate_reme())
    if not found:
        print("reme not started. Try: reme start", file=sys.stderr)
        sys.exit(1)
    host, port, pid = found
    print(f"HOST={host} PORT={port} PID={pid or 'unknown'}")


def _start_application(arguments: dict, environment: dict, inherited: dict[str, str]) -> None:
    """Resolve startup configuration and run the application."""
    exit_on_stdin_eof = arguments.pop("exit_on_stdin_eof", False)
    if not isinstance(exit_on_stdin_eof, bool):
        raise ValueError("exit_on_stdin_eof must be a boolean")
    connection = prepare_start_connection(arguments)
    service = connection["service"]
    if exit_on_stdin_eof and service.get("backend") != "http":
        raise ValueError("exit_on_stdin_eof requires an HTTP service")
    if service.get("backend") != "cli" and not precheck_start(service):
        return
    if service.get("backend") == "http":
        from .daemon.supervisor import (
            run_supervised,  # pylint: disable=import-outside-toplevel
        )

        run_supervised(arguments, connection, inherited, environment, exit_on_stdin_eof=exit_on_stdin_eof)
        return
    token = os.environ.pop(REME_API_TOKEN, None)
    try:
        kwargs = prepare_start_config(arguments)
        kwargs["environment"] = {key: value for key, value in environment.items() if key != REME_API_TOKEN}
        app = Application(**kwargs)
        if service.get("backend") == "mcp":
            app.context.service.api_token = token or ""
        app.run_app()
    finally:
        if token is not None:
            os.environ[REME_API_TOKEN] = token


def main() -> None:
    """Parse CLI arguments and launch the appropriate mode."""
    action, arguments = _parse_cli_invocation(sys.argv[1:])

    if action == "plugins":
        # Package management is local-only and must not load application config,
        # environment files, or a running service.
        _run_plugin_command(arguments)
        return

    inherited = dict(os.environ)
    environment = load_env()
    kwargs = parse_kwargs(*arguments)
    if action == "start":
        _start_application(kwargs, environment, inherited)
    elif action == "find_reme":
        cli_find_reme()
    else:
        asyncio.run(call_server(action, **kwargs))


if __name__ == "__main__":
    main()
