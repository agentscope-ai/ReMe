"""Choose the execution mode before allocating any application resources."""

import asyncio
import os
import sys

from ...config import resolve_app_config
from ...config.start import connection_config, local_job_config
from ...constants import REME_API_TOKEN, REME_DEFAULT_HOST, REME_DEFAULT_PORT, normalize_connect_host
from ...core.application import Application
from ...daemon.discovery import find_reme, locate_reme, should_precheck_start
from ...daemon.supervisor import run_supervised
from ...plugin import resolve_plugin_runtime
from ...schema import ServiceConfig
from ..base import create_service
from .local import run_local
from .stdin import fill_stdin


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


def start_application(arguments: dict, environment: dict, inherited: dict[str, str]) -> None:
    """Start a managed HTTP worker, a standalone service or one local invocation."""
    arguments = dict(arguments)
    exit_on_stdin_eof = arguments.pop("exit_on_stdin_eof", False)
    if not isinstance(exit_on_stdin_eof, bool):
        raise ValueError("exit_on_stdin_eof must be a boolean")
    service = None
    if "job" not in arguments:
        connection = connection_config(arguments)
        service = resolve_plugin_runtime(connection).config.get("service") or {}
        backend = ServiceConfig.model_validate(service).backend
        if not backend:
            raise ValueError("Specify a service backend or use 'reme start job=<name>'")
        if should_precheck_start(service) and not precheck_start(service):
            return
        if backend == "http":
            run_supervised(
                arguments,
                {"service": service, "plugins": connection.get("plugins", [])},
                inherited,
                environment,
                exit_on_stdin_eof=exit_on_stdin_eof,
            )
            return
    if exit_on_stdin_eof:
        raise ValueError("exit_on_stdin_eof requires an HTTP service")

    token = os.environ.pop(REME_API_TOKEN, None)
    public_env = {key: value for key, value in environment.items() if key != REME_API_TOKEN}
    try:
        if service is None:
            job, job_args, config = local_job_config(arguments)
            job_args = fill_stdin(job, job_args)
            config["environment"] = public_env
            asyncio.run(run_local(Application(**config), job, job_args))
            return

        if service.get("transport") == "stdio":
            arguments.update(log_config=False, log_to_console=False)
        config = resolve_app_config(**arguments)
        config["environment"] = public_env
        app = Application(**config)
        asyncio.run(create_service(app, api_token=token or "").serve(app))
    finally:
        if token is not None:
            os.environ[REME_API_TOKEN] = token
