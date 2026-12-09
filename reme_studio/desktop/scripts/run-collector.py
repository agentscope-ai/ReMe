"""Run desktop-owned dialogue jobs until Electron closes its input pipe."""

import asyncio
from pathlib import Path
import sys

from reme.config import resolve_app_config
from reme.core.application import Application


async def run(endpoint, workspace, sources):
    """Share the collector preset and the normal Application startup and shutdown."""
    client = {
        "backend": "http",
        "base_url": endpoint,
        "timeout": 30,
        "expected_workspace": workspace,
        "api_token_env": "REME_REMOTE_API_TOKEN",
        "platform_token_env": "REME_REMOTE_PLATFORM_TOKEN",
    }
    config = resolve_app_config(
        config="collector",
        workspace_dir=str(Path.cwd()),
        components={"client": {"remote": client}},
        jobs={f"{source}_dialogue_cron": {"enabled": True, "remote_client": "remote"} for source in sources},
        enable_logo=False,
        log_config=False,
        log_to_console=False,
    )
    async with Application(**config):
        print("ready", flush=True)
        await asyncio.to_thread(sys.stdin.buffer.read, 1)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1], sys.argv[2], sys.argv[3:]))
