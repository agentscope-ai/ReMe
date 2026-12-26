"""Private child entry point. Serve ReMe directly on its public listener."""

import asyncio
import json
import os
import socket
import sys

from ..services import HttpService, create_service
from ..services.http.launch import register_launch_routes
from . import WORKER_READY
from .discovery import worker_record
from .launch_management import LaunchManagement


def managed_server(manager, token, restart, *, mount=None, configure_app=None, **server_options):
    """Assemble jobs and launch management on the same HTTP server."""
    app = manager.app
    if configure_app is not None:
        configure_app(app)

    async def request_restart(request, defer):
        receipt = await manager.reserve(request, request.expected_run_id)
        run_id = receipt["run_id"]
        try:
            if defer is None:
                # An in-process call has no network response to flush.
                await manager.acknowledge(run_id, restart)
            else:
                defer(run_id)
        except BaseException:
            manager.cancel(run_id)
            raise
        return receipt

    app.context.metadata["launch.run_id"] = manager.run_id
    app.context.metadata["launch.restart"] = request_restart

    service = create_service(app, api_token=token)
    if not isinstance(service, HttpService):
        raise TypeError("Managed workers require HttpService")

    def mount_routes(host):
        register_launch_routes(host, manager, restart)
        if mount is not None:
            mount(host)

    return service.build_server(app, mount=mount_routes, managed=True, **server_options)


def local_server(inputs, baseline, restart):
    """Build the normal supervised HTTP server from its complete launch inputs."""
    manager = LaunchManagement.from_worker(inputs, baseline)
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

    ready = asyncio.Event()

    async def supervise():
        # Uvicorn sets started only after application startup and listener binding.
        while not server.started:
            await asyncio.sleep(0.05)
        with worker_record(server.config.port):
            try:
                await loop.sock_sendall(channel, WORKER_READY)
                ready.set()
                await loop.sock_recv(channel, 1)
            except OSError:
                pass
            server.should_exit = True

    async def restart(candidate, connection, run_id):
        await ready.wait()
        await loop.sock_sendall(channel, json.dumps([candidate, connection, run_id]).encode())
        channel.shutdown(socket.SHUT_WR)

    server = server_factory(inputs, baseline, restart)
    async with asyncio.TaskGroup() as tasks:
        watcher = tasks.create_task(supervise())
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
