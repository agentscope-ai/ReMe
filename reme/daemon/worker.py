"""Private child entry point. Serve ReMe directly on its public listener."""

import asyncio
import json
import os
import socket
import sys
import threading

import uvicorn

from ..components.service.launch_management import LaunchManagement
from ..core.application import Application


async def serve(channel: socket.socket, inputs: dict):
    """Run one application until shutdown or a restart handoff."""
    launch = inputs["launch"]
    # Reconstruct the cold environment for candidate validation, including removed overrides.
    baseline = dict(os.environ)
    for key in launch["env"]:
        baseline.pop(key, None)
    baseline.update(inputs["baseline"])
    manager = LaunchManagement(launch, baseline, inputs["sources"], inputs["dotenv"], inputs["token"], inputs["run_id"])
    app = Application(**manager.config)
    app.context.metadata["launch.run_id"] = manager.run_id
    service = app.context.service
    service.build_service(app)
    service.add_jobs(app)
    options = {"timeout_graceful_shutdown": 5, **service.kwargs}
    server = uvicorn.Server(uvicorn.Config(service.service, host=service.host, port=service.port, **options))
    loop = asyncio.get_running_loop()

    def stop_with_parent():
        try:
            channel.recv(1)
        except OSError:
            pass
        if not loop.is_closed():
            loop.call_soon_threadsafe(setattr, server, "should_exit", True)

    def restart(candidate, listener, run_id):
        channel.sendall((json.dumps([candidate, listener, run_id]) + "\n").encode())
        server.should_exit = True

    manager.register(service.service, app.context, restart)
    service.finalize_service(app)
    threading.Thread(target=stop_with_parent, daemon=True).start()
    await server.serve()
    if not server.started:
        raise SystemExit(1)


def main():
    """Receive the private channel and launch inputs without exposing them in argv."""
    inputs = json.load(sys.stdin.buffer)
    descriptor = inputs.pop("socket")
    channel = socket.fromshare(bytes.fromhex(descriptor)) if os.name == "nt" else socket.socket(fileno=descriptor)
    channel.set_inheritable(False)
    with channel:
        asyncio.run(serve(channel, inputs))


if __name__ == "__main__":
    main()
