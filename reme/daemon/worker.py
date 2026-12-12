"""Private child entry point. Serve ReMe directly on its public listener."""

import asyncio
import json
import os
import socket
import sys
from contextlib import asynccontextmanager

import uvicorn

from ..components.service.launch_routes import register_launch_routes
from ..core.application import Application
from .launch_management import LaunchManagement


def managed_server(manager, token, restart, *, mount=None, configure_app=None, **server_options):
    """Assemble Studio, jobs and launch management before installing the web fallback."""
    app = Application(**manager.application_config())
    if configure_app is not None:
        configure_app(app)
    app.context.metadata["launch.run_id"] = manager.run_id

    def describe():
        result = manager.describe()
        return {**result.answer, **result.metadata}

    app.context.metadata["launch.describe"] = describe
    service = app.context.service
    service.build_service(app, api_token=token)
    service.add_jobs(app)
    register_launch_routes(service, manager, restart)
    if mount:
        mount(service)
    service.finalize_service(app)
    options = {**service.kwargs, **server_options, "lifespan": "on"}
    # HTTP draining shares the worker deadline with application cleanup on every launch.
    drain = options.get("timeout_graceful_shutdown")
    options["timeout_graceful_shutdown"] = 2 if drain is None else max(0, min(2, int(drain)))
    server = uvicorn.Server(uvicorn.Config(service.service, host=service.host, port=service.port, **options))
    application_lifespan = service.service.router.lifespan_context

    @asynccontextmanager
    async def lifespan(api):
        async with application_lifespan(api) as state:
            try:
                yield state
            finally:
                # Uvicorn cancels expired requests, then immediately starts lifespan shutdown.
                # Their finalizers can still be using sessions and other Application resources.
                await asyncio.gather(*server.server_state.tasks, return_exceptions=True)

    service.service.router.lifespan_context = lifespan
    return server


def local_server(inputs, baseline, restart):
    """Build the normal supervised HTTP server from its complete launch inputs."""
    manager = LaunchManagement(inputs["launch"], baseline, inputs["sources"], inputs["dotenv"], inputs["run_id"])
    return managed_server(manager, inputs["token"], restart)


async def serve(channel: socket.socket, inputs: dict, server_factory=local_server):
    """Run one application until shutdown or a restart handoff."""
    launch = inputs["launch"]
    # Reconstruct the cold environment for candidate validation, including removed overrides.
    baseline = dict(os.environ)
    for key in launch["env"]:
        baseline.pop(key, None)
    baseline.update(inputs["baseline"])
    loop = asyncio.get_running_loop()
    channel.setblocking(False)

    async def stop_with_parent():
        try:
            await loop.sock_recv(channel, 1)
        except OSError:
            pass
        server.should_exit = True

    async def restart(candidate, connection, run_id):
        await loop.sock_sendall(channel, json.dumps([candidate, connection, run_id]).encode())
        channel.shutdown(socket.SHUT_WR)

    server = server_factory(inputs, baseline, restart)
    async with asyncio.TaskGroup() as tasks:
        watcher = tasks.create_task(stop_with_parent())
        try:
            await server.serve()
        finally:
            watcher.cancel()
    if not server.started or server.lifespan.should_exit:
        raise SystemExit(1)


def main(server_factory=local_server):
    """Receive the private channel and launch inputs without exposing them in argv."""
    inputs = json.load(sys.stdin.buffer)
    descriptor = inputs.pop("socket")
    channel = socket.fromshare(bytes.fromhex(descriptor)) if os.name == "nt" else socket.socket(fileno=descriptor)
    channel.set_inheritable(False)
    with channel:
        asyncio.run(serve(channel, inputs, server_factory))


if __name__ == "__main__":
    main()
