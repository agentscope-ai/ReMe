"""HTTP readiness and acknowledgement for managed restarts."""

from fastapi import Header, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.routing import Route

from ...schema import Response
from ...schema.launch import LaunchArgs


def register_launch_routes(service, controller, handoff):
    api = service.api
    run_id = controller.run_id
    restart = service.app_context.jobs["restart_service"]

    async def ready(request: Request):
        # A browser on the previous port knows the acknowledged run ID but cannot
        # send credentials to a new origin. Only a fully started worker can reply.
        if request.headers.get("if-match") != run_id:
            raise HTTPException(412, "Worker does not match the requested run")
        return JSONResponse({"run_id": run_id}, headers={"Cache-Control": "no-store"})

    service.add_public_route(Route("/health_check", endpoint=ready, methods=["GET"]))

    class AcceptedRestart(JSONResponse):
        """Deliver the acknowledgement before handing the launch to the parent."""

        def __init__(self, result):
            self.reservation = result.answer["run_id"]
            super().__init__(result.model_dump(), status_code=202)

        async def __call__(self, scope, receive, send):
            try:
                # Uvicorn can silently discard sends after a disconnect during preflight.
                if await Request(scope, receive).is_disconnected():
                    controller.cancel(self.reservation)
                    return
                await super().__call__(scope, receive, send)
                await controller.acknowledge(self.reservation, handoff)
            except BaseException:
                controller.cancel(self.reservation)
                raise

    @api.post("/restart_service", status_code=202, response_model=Response)
    async def restart_service(args: LaunchArgs, if_match: str | None = Header(default=None, alias="If-Match")):
        result = await restart(args=args, if_match=if_match, _reserve=controller.reserve)
        if not result.success:
            raise HTTPException(result.metadata.get("status_code", 500), result.answer)
        return AcceptedRestart(result)

    @api.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        if request.scope.get("endpoint") is restart_service:
            return JSONResponse({"detail": "Invalid launch parameters"}, status_code=422)
        return await request_validation_exception_handler(request, error)
