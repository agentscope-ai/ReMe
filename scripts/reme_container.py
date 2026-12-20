"""Container startup and health checks using ReMe's existing CLI contract."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def start_command(arguments: list[str], environment: dict[str, str]) -> list[str]:
    """Add container defaults only to `start`; explicit CLI arguments win."""
    from reme.config import deep_merge_config, parse_kwargs

    defaults = {"log_to_file": False}
    if config := environment.get("REME_CONFIG"):
        defaults["config"] = config
    if workspace := environment.get("REME_WORKSPACE_DIR"):
        defaults["workspace_dir"] = workspace
    service = {}
    if host := environment.get("REME_HOST"):
        service["host"] = host
    if port := environment.get("REME_PORT"):
        service["port"] = int(port)
    if service:
        defaults["service"] = service
    overrides = deep_merge_config(defaults, parse_kwargs(*arguments))
    return ["reme", "start", *[f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in overrides.items()]]


def healthcheck() -> int:
    """Probe the currently running child's listener, including after a port change."""
    from reme.components.client.loopback import local_response
    from reme.config import load_env
    from reme.constants import normalize_connect_host
    from reme.daemon.discovery import running_http_workers

    try:
        _, _, host, port, _ = next(running_http_workers())
        load_env()
        with local_response(normalize_connect_host(host), port, "health_check", {}, timeout=4) as response:
            payload = json.load(response)
        healthy = payload.get("metadata", {}).get("health", {}).get("healthy")
        if payload.get("success") is True and healthy is True:
            return 0
    except (StopIteration, OSError, RuntimeError, ValueError, TypeError, AttributeError):
        pass
    print("ReMe HTTP health check failed; inspect the container logs and POST /health_check", file=sys.stderr)
    return 1


def main() -> int:
    """Prepare startup, then replace this process so signals reach ReMe."""
    arguments = sys.argv[1:]
    if arguments == ["--healthcheck"]:
        return healthcheck()

    Path(os.environ.get("HOME", "/tmp/reme-home")).mkdir(parents=True, exist_ok=True)
    if not arguments:
        arguments = ["start"]
    start_actions = {"start", "-start", "--start"}
    if len(arguments) >= 2 and arguments[0] == "reme" and arguments[1] in start_actions:
        arguments = arguments[1:]
    if arguments[0] in start_actions:
        arguments = start_command(arguments[1:], dict(os.environ))
    os.execvp(arguments[0], arguments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
