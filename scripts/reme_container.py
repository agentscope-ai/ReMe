"""Container startup and health checks using ReMe's existing CLI contract."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def start_command(arguments: list[str], environment: dict[str, str]) -> list[str]:
    """Add container defaults only to `start`; explicit CLI arguments win."""
    from reme_app.config import merge
    from reme_app.services.cli import parse

    defaults = {}
    if config := environment.get("REME_CONFIG"):
        defaults["config"] = config
    if workspace := environment.get("REME_WORKSPACE_DIR"):
        defaults["workspace"] = {"root": workspace}
    service = {}
    if host := environment.get("REME_HOST"):
        service["host"] = host
    if port := environment.get("REME_PORT"):
        service["port"] = int(port)
    if service:
        defaults["service"] = service
    overrides = merge(defaults, parse(arguments))
    if "config" not in overrides and "plugins" not in overrides:
        overrides["plugins"] = ["file-system"]
    return ["reme", "start", *[f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in overrides.items()]]


def healthcheck() -> int:
    """Probe the currently running child's listener, including after a port change."""
    import asyncio

    import httpx
    from reme import ReMe
    from reme_app import FlowError
    from reme_app.config import LaunchEnvironment
    from reme_app.services.cli import daemon, parse

    try:
        with LaunchEnvironment().applied():
            config = parse(start_command([], dict(os.environ))[2:])
            status = asyncio.run(daemon(ReMe, "status", config, {}))
            if not status["ready"]:
                return 1
            headers = {}
            if token := os.getenv("REME_TOKEN"):
                headers["Authorization"] = "Bearer " + token
            response = httpx.post(
                status["url"] + "/jobs/health_check",
                json={},
                headers=headers,
                timeout=4,
                follow_redirects=False,
                trust_env=False,
            )
            response.raise_for_status()
            data = response.json()
            if data["success"] and data["answer"]["ready"] and data["answer"]["worker_id"] == status["worker_id"]:
                return 0
    except (OSError, KeyError, TypeError, ValueError, FlowError, httpx.HTTPError):
        pass
    print("ReMe readiness check failed. Inspect the container logs and POST /jobs/health_check.", file=sys.stderr)
    return 1


def main() -> int:
    """Prepare startup, then replace this process so signals reach ReMe."""
    arguments = sys.argv[1:]
    if arguments == ["--healthcheck"]:
        return healthcheck()

    Path(os.environ.get("HOME", "/tmp/reme-home")).mkdir(parents=True, exist_ok=True)
    if not arguments:
        arguments = ["start"]
    if arguments[:2] == ["reme", "start"]:
        arguments = arguments[1:]
    if arguments[0] == "start":
        arguments = start_command(arguments[1:], dict(os.environ))
    os.execvp(arguments[0], arguments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
