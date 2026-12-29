"""A small duplex service for exercising real daemon and socket lifetimes."""

import asyncio
import os
import sys
from contextlib import aclosing

from reme_app import BaseStep, register
from sample_app import Sample
from starlette.responses import JSONResponse


@register("wait_for_release")
class WaitForRelease(BaseStep):
    async def execute(self, ctx):
        await ctx.emit(ctx.metadata["execution_id"])
        await ctx.app.release.wait()


class RouteApp(Sample):
    backends = (*Sample.backends, sys.modules[__name__])

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.release = asyncio.Event()

    @classmethod
    def register_routes(cls, routes):
        routes.http("POST", "/api/restart", cls.restart)
        routes.websocket("/api/control", cls.control)
        if os.getenv("SAMPLE_SETTING") == "duplicate":
            routes.websocket("/api/control", cls.control)

    async def restart(self, request):
        result = await self.call("manage_service", action="restart")
        return JSONResponse(result.model_dump(mode="json"))

    async def control(self, socket):
        await socket.accept()
        probe = await self.component("probe")
        probe.marker = self.paths.launch / f"{self.worker_id}.closed"
        active = None

        async def pump(job):
            async with aclosing(self.stream(job)) as stream:
                async for chunk in stream:
                    if chunk.event == "data":
                        await socket.send_text(chunk.data)

        async def stop():
            if active:
                active.cancel()
                await asyncio.gather(active, return_exceptions=True)

        try:
            async for command in socket.iter_text():
                if command in {"stop_on_close", "run_on_close"}:
                    await stop()
                    active = asyncio.create_task(pump(command))
                elif command == "interrupt":
                    await stop()
                    await socket.send_text("stopped")
                elif command == "release":
                    self.release.set()
                elif command in {"restart", "status"}:
                    result = await self.call("manage_service", action=command)
                    await socket.send_json(result.model_dump(mode="json"))
                elif command == "ping":
                    result = await self.call("ping")
                    await socket.send_text(result.answer if result.success else result.metadata["error"]["code"])
                elif command == "bulk":
                    await socket.send_text("sending")
                    block = bytes(128 * 1024)
                    for _ in range(128):
                        await socket.send_bytes(block)
        finally:
            await stop()
