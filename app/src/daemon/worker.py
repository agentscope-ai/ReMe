import asyncio
import importlib
import json
import logging
import sys

import uvicorn

from ..components.daemon_client import LocalDaemonClient
from ..config.plan import RuntimePlan
from ..services.http import HttpService
from ..services.routes import reject


async def run(spec):
    cls = getattr(importlib.import_module(spec["module"]), spec["name"])
    plan = RuntimePlan.restore(cls, spec["plan"])
    async with LocalDaemonClient(settings=spec["endpoint"]) as client:
        app = cls(runtime_plan=plan, daemon_client=client, worker_id=spec["worker_id"])
        await _serve(app)


async def _serve(app):
    logging.basicConfig(level=app.config.logging.level, stream=sys.stderr)
    for name, plugin in app.plugins.loaded.items():
        app.logger.info("Plugin %s from %s %s", name, plugin["distribution"], plugin["version"])
    svc = app.config.service
    api = HttpService(app).api
    ready = asyncio.Event()

    async def serve(scope, receive, send):
        # Uvicorn binds the port before the daemon receives our first heartbeat.
        if scope["type"] in {"http", "websocket"}:
            await ready.wait()
            if server.should_exit:
                return await reject(scope, receive, send, "unavailable")
        await api(scope, receive, send)

    bound = asyncio.Event()

    class WorkerServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started:
                bound.set()

        async def shutdown(self, sockets=None):
            self.should_exit = True
            pulse.cancel()
            app.drained = True
            ready.set()
            await super().shutdown(sockets)

    server = WorkerServer(
        uvicorn.Config(
            serve,
            host=svc.host,
            port=svc.port,
            log_level="warning",
            access_log=False,
            # The supervisor enforces the total deadline. Leave time for lifespan cleanup.
            timeout_graceful_shutdown=app.config.daemon.drain_timeout / 2,
        )
    )

    async def heartbeat():
        await bound.wait()
        await app.schedules.restore()
        while True:
            result = await app.daemon.heartbeat(
                registered=len(app.job_manager.jobs),
                running=len(app.job_manager.handles),
            )
            app.drained = result["drained"]
            for event in result["events"]:
                app.events.publish(**event)
            if not ready.is_set():
                app.scheduler = True
                app.schedules.start()
                ready.set()
            await asyncio.sleep(0.4)

    pulse = asyncio.create_task(heartbeat())

    def on_exit(task):
        if not task.cancelled() and (error := task.exception()):
            app.logger.error("Worker heartbeat failed: %s", type(error).__name__)
            server.should_exit = True
            ready.set()

    pulse.add_done_callback(on_exit)
    try:
        await server.serve()
    finally:
        pulse.cancel()
        await asyncio.gather(pulse, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(run(json.loads(sys.stdin.buffer.readline())))
