"""Dispatch the ReMe command line without constructing an application."""

import os
import sys

from .config import load_env, parse_action, parse_kwargs


def main() -> None:
    """Dispatch a command before parsing its arguments."""
    if len(sys.argv) < 2:
        raise ValueError("No arguments provided")
    action = parse_action(sys.argv[1])
    arguments = sys.argv[2:]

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
