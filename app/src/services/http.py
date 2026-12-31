"""Serve Job calls over HTTP with a shared admission and validation path for JSON and SSE."""

import asyncio
import json
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from ..core.access import bind_caller
from ..schema import FlowError, Response
from .auth import WEB_CHALLENGE, Access
from .restart import RestartHandoff, record_restart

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


async def _request_scope():
    """Keep the caller bound while the server sends a deferred response body."""
    async with AsyncExitStack() as stack:
        yield stack


async def _arguments(request: Request, limit: int | None) -> dict:
    body = bytearray()
    async for chunk in request.stream():
        if limit is not None and len(body) + len(chunk) > limit:
            raise FlowError("too_large")
        body.extend(chunk)
    try:
        params = json.loads(body) if body else {}
    except ValueError:
        raise FlowError("invalid_request") from None
    if not isinstance(params, dict):
        raise FlowError("invalid_request")
    return params


def _match_worker(request, model, worker_id):
    """Check the HTTP precondition before opening SSE and pin the daemon operation to the same worker."""
    if "if-match" not in request.headers:
        return model
    if request.headers["if-match"].strip('"') != worker_id or model.expected_worker_id not in (None, worker_id):
        raise FlowError("stale_worker")
    return model.model_copy(update={"expected_worker_id": worker_id})


def _render_result(result, *, request, web):
    restart = request is not None and record_restart(request, result)
    if web:
        result.metadata = {k: v for k, v in result.metadata.items() if k in {"request_id", "error", "duration_ms"}}
    return restart


async def _events(iterator, *, request, web):
    async with aclosing(iterator):
        pending = None
        try:
            while True:
                if not pending:
                    pending = asyncio.create_task(anext(iterator))
                if not (await asyncio.wait([pending], timeout=15))[0]:
                    yield ": ping\n\n"
                    continue
                item = pending.result()
                pending = None
                if item.event == "done":
                    _render_result(item.data, request=request, web=web)
                yield "data: " + item.model_dump_json() + "\n\n"
                if item.event == "done":
                    return
        finally:
            if pending:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)


class HttpService:
    def __init__(self, app):
        self.app = app
        self.access = Access(app)
        cfg = app.config.service
        self.mcp = None
        self.api = FastAPI(lifespan=self.lifespan, docs_url=None, redoc_url=None, openapi_url=None)
        if app.daemon:
            self.api.add_middleware(RestartHandoff, daemon=app.daemon)
        if cfg.mcp.enabled:
            from .mcp import MCPMount

            self.mcp = MCPMount(app, self.access)
            self.api.router.routes.append(Route(cfg.mcp.path, endpoint=self.mcp, include_in_schema=False))
        self.api.add_api_route("/jobs/{job_name}", self.dispatch, methods=["POST"])
        if app.runtime_plan.routes:
            from .routes import mount_routes

            mount_routes(self)
        if cfg.web.enabled:
            from .web import mount_web

            mount_web(self.api, app, self.access)

    @asynccontextmanager
    async def lifespan(self, api):
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(self.app)
            if self.mcp:
                await self.mcp.enter(stack)
            yield

    async def dispatch(
        self,
        job_name: str,
        request: Request,
        scope: Annotated[AsyncExitStack, Depends(_request_scope, scope="request")],
    ):
        restart = None
        web = self.app.config.service.web.enabled and request.headers.get("authorization", "").startswith("Basic ")
        try:
            caller = self.access.authenticate(request.headers, "web" if web else "http")
            scope.enter_context(bind_caller(self.app, caller))
            manager = self.app.job_manager
            job = manager.get_visible(job_name, caller)
            if not job:
                raise FlowError("not_found")
            manager.check_admission(job)
            custom = await self.app.http_response(job, request, caller)
            if custom is not None:
                return custom
            params = await _arguments(request, self.app.config.service.web.max_body_bytes if web else None)
            model, action = job.prepare_call(params, caller)
            if job.full_name == "builtin.manage_service" and action == "restart":
                restart = request
                model = _match_worker(request, model, self.app.worker_id)
            prepared = model, action
            if "text/event-stream" in request.headers.get("accept", "").lower():
                events = _events(job.stream(params, caller, prepared=prepared), request=restart, web=web)
                # A failed ASGI send leaves the generator suspended at its last yield.
                await scope.enter_async_context(aclosing(events))
                return StreamingResponse(
                    events,
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-store"},
                )
            running = manager.background(manager.call_visible(job, params, caller, prepared=prepared))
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
        except FlowError as exc:
            result = Response().fail(exc)
        status = 202 if _render_result(result, request=restart, web=web) else 200
        if not result.success:
            status = STATUS.get(result.metadata["error"]["code"], 400)
        return JSONResponse(
            result.model_dump(mode="json"),
            status_code=status,
            headers=({"Cache-Control": "no-store", **(WEB_CHALLENGE if status == 401 else {})} if web else None),
        )
