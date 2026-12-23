"""Dispatch the ReMe command line without constructing an application."""

import json
import os
import sys
from collections.abc import Sequence

from .config import load_env, parse_action, parse_kwargs


def _parse_cli_invocation(argv: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """Parse only the grammar shared by every CLI command family."""
    if not argv:
        raise ValueError("No arguments provided")
    action, arguments = parse_action(argv[0]), tuple(argv[1:])
    if action == "help" and arguments and "=" not in arguments[0]:
        arguments = ("job=" + json.dumps(arguments[0]), *arguments[1:])
    return action, arguments


def main() -> None:
    """Parse CLI arguments and launch the appropriate mode."""
    action, arguments = _parse_cli_invocation(sys.argv[1:])

    if action == "plugins":
        from .services.cli.plugins import plugin_cli

        if status := plugin_cli(arguments):
            raise SystemExit(status)
        return

    inherited = dict(os.environ)
    environment = load_env()
    kwargs = parse_kwargs(*arguments)
    if action in ("start", "find_reme"):
        from .services.cli import start

    if action == "start":
        start.start_application(kwargs, environment, inherited)
    elif action == "mcp":
        import asyncio

        from .services.mcp.bridge import serve_stdio

        asyncio.run(serve_stdio(**kwargs))
    elif action == "find_reme":
        start.cli_find_reme()
    else:
        from .services.cli import remote

        remote.call_server(action, **kwargs)


if __name__ == "__main__":
    main()
