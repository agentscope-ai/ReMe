"""Readiness and response delivery for supervised workers."""

from fastapi import HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.routing import Route

from ...schema.launch import LaunchRejected


class RestartHandoff:
    """Tie a reservation to the HTTP response carrying its receipt, including MCP streams."""

    def __init__(self, app, controller, handoff, mcp_path):
        self.app = app
        self.controller = controller
        self.handoff = handoff
        self.mcp_path = mcp_path

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in ("/restart_service", self.mcp_path)
        ):
            return await self.app(scope, receive, send)

        reservation = None
        closed = False
        receipt = bytearray()
        delivered = False
        successful = False

        def defer(run_id):
            nonlocal reservation
            # A FastMCP session task can finish preflight after its HTTP request has ended.
            if closed:
                raise LaunchRejected(409, "Restart request disconnected")
            reservation = run_id

        async def receive_message():
            nonlocal closed
            message = await receive()
            if message["type"] == "http.disconnect":
                closed = True
            return message

        async def send_message(message):
            nonlocal delivered, successful
            if message["type"] == "http.response.start":
                successful = 200 <= message["status"] < 300
                if reservation and scope["path"] != self.mcp_path:
                    # Uvicorn may silently discard writes after a disconnect during preflight.
                    await Request(scope, receive_message).is_disconnected()
            if closed:
                return
            await send(message)
            # MCP can send HTTP 200 followed by an error or an empty stream. Require the actual receipt.
            if reservation and message["type"] == "http.response.body":
                receipt.extend(message.get("body", b""))
                if not message.get("more_body"):
                    delivered = reservation.encode() in receipt

        scope["reme.defer_restart"] = defer
        try:
            await self.app(scope, receive_message, send_message)
            if delivered and successful:
                await self.controller.acknowledge(reservation, self.handoff)
                reservation = None
        finally:
            closed = True
            if reservation:
                self.controller.cancel(reservation)


def register_launch_routes(service, controller, handoff):
    run_id = controller.run_id

    async def ready(request: Request):
        # A browser on the previous port knows the acknowledged run ID but cannot
        # send credentials to a new origin. Only a fully started worker can reply.
        if request.headers.get("if-match") != run_id:
            raise HTTPException(412, "Worker does not match the requested run")
        return JSONResponse({"run_id": run_id}, headers={"Cache-Control": "no-store"})

    service.add_public_route(Route("/health_check", endpoint=ready, methods=["GET"]))
    service.api.add_middleware(RestartHandoff, controller=controller, handoff=handoff, mcp_path=service.mcp_path)

    @service.api.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        if request.url.path == "/restart_service":
            return JSONResponse({"detail": "Invalid launch parameters"}, status_code=422)
        return await request_validation_exception_handler(request, error)
