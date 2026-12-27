import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from ...schema import FlowError, Response
from ..auth import Access
from ..mcp import MCPMount
from ..restart import RestartHandoff, record_restart
from .sse import events
from .web import CHALLENGE, mount_web

STATUS = {
    "invalid_request": 422,
    "too_large": 413,
    "not_started": 503,
    "unauthenticated": 401,
    "forbidden": 403,
    "not_found": 404,
    "stale_worker": 409,
    "busy": 409,
    "restart_in_progress": 409,
    "unavailable": 503,
    "not_ready": 503,
    "daemon_unavailable": 503,
    "draining": 503,
    "outcome_unknown": 504,
    "internal_error": 500,
}


class HttpService:
    def __init__(self, app):
        self.app = app
        self.access = Access(app)
        cfg = app.config.service
        self.mcp = MCPMount(app, self.access) if cfg.mcp.enabled else None
        self.api = FastAPI(lifespan=self.lifespan, docs_url=None, redoc_url=None, openapi_url=None)
        if app.daemon:
            self.api.add_middleware(RestartHandoff, daemon=app.daemon)
        if self.mcp:
            self.api.router.routes.append(Route(cfg.mcp.path, endpoint=self.mcp, include_in_schema=False))
        self.api.add_api_route("/jobs/{job_name}", self.dispatch, methods=["POST"])
        if cfg.web.enabled:
            mount_web(self.api, app, self.access)

    @asynccontextmanager
    async def lifespan(self, api):
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(self.app)
            if self.mcp:
                await self.mcp.enter(stack)
            yield

    async def dispatch(self, job_name: str, request: Request):
        status = 200
        web = self.app.config.service.web.enabled and request.headers.get("authorization", "").startswith("Basic ")
        try:
            caller = self.access.authenticate(request.headers, "web" if web else "http")
            job = self.app.job_manager.get_visible(job_name, caller)
            if not job:
                raise FlowError("not_found")
            custom = await self.app.http_response(job, request, caller)
            if custom is not None:
                return custom
            try:
                if web:
                    body = bytearray()
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > self.app.config.service.web.max_body_bytes:
                            raise FlowError("too_large")
                        body.extend(chunk)
                    params = json.loads(body) if body else {}
                else:
                    params = await request.json() if await request.body() else {}
            except ValueError:
                raise FlowError("invalid_request") from None
            if not isinstance(params, dict):
                raise FlowError("invalid_request")
            restart = job.full_name == "builtin.manage_service" and params.get("action") == "restart"
            if restart and "if-match" in request.headers:
                wid = request.headers["if-match"].strip('"')
                if params.setdefault("expected_worker_id", wid) != wid:
                    raise FlowError("stale_worker")
            if "text/event-stream" in request.headers.get("accept", "").lower():
                if not self.app.started:
                    raise FlowError("not_started")
                if self.app.schedules.drained:
                    raise FlowError("draining")
                prepared = job.prepare_call(params, caller)
                return StreamingResponse(
                    events(job.stream(params, caller, prepared=prepared), request=request if restart else None),
                    media_type="text/event-stream",
                )
            manager = self.app.job_manager
            running = manager.background(manager.call_visible(job, params, caller))
            disconnect = asyncio.ensure_future(request.receive())
            try:
                await asyncio.wait([running, disconnect], return_when=asyncio.FIRST_COMPLETED)
                if not running.done():
                    raise FlowError("disconnected")
                result = running.result()
            finally:
                disconnect.cancel()
                if job.config.cancel_on_disconnect:
                    running.cancel()
                    await asyncio.gather(running, return_exceptions=True)
                await asyncio.gather(disconnect, return_exceptions=True)
            if record_restart(request, result):
                status = 202
        except FlowError as exc:
            result = Response().fail(exc)
        if not result.success:
            status = STATUS.get(result.metadata["error"]["code"], 400)
        if web:
            result.metadata = {k: v for k, v in result.metadata.items() if k in {"request_id", "error", "duration_ms"}}
        return JSONResponse(
            result.model_dump(mode="json"),
            status_code=status,
            headers=({"Cache-Control": "no-store", **(CHALLENGE if status == 401 else {})} if web else None),
        )
