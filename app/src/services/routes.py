"""Mount declared application routes on the existing authenticated server."""

from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute

from ..core.access import bind_caller
from ..schema import FlowError, Response


async def reject(scope, receive, send, code):
    if scope["type"] == "websocket":
        # A close before accept rejects the handshake at the HTTP layer.
        await send({"type": "websocket.close", "code": 1008 if code == "unauthenticated" else 1013})
        return
    response = Response().fail(FlowError(code))
    status = 401 if code == "unauthenticated" else 503
    await JSONResponse(response.model_dump(mode="json"), status_code=status)(scope, receive, send)


class RouteAccess:
    """Keep the caller bound until the final response body or socket disconnect."""

    def __init__(self, app, *, service):
        self.app = app
        self.service = service

    async def __call__(self, scope, receive, send):
        try:
            caller = self.service.access.authenticate(Headers(scope=scope), scope["type"], custom_route=True)
        except FlowError as exc:
            return await reject(scope, receive, send, exc.code)
        if not self.service.app.started:
            return await reject(scope, receive, send, "not_started")
        if self.service.app.drained:
            return await reject(scope, receive, send, "draining")
        with bind_caller(self.service.app, caller):
            await self.app(scope, receive, send)


def mount_routes(service):
    middleware = [Middleware(RouteAccess, service=service)]
    for method, path, name in service.app.runtime_plan.routes:
        endpoint = getattr(service.app, name)
        if method == "WEBSOCKET":
            route = WebSocketRoute(path, endpoint, middleware=middleware)
        else:
            route = Route(path, endpoint, methods=[method], middleware=middleware, include_in_schema=False)
        service.api.router.routes.append(route)
