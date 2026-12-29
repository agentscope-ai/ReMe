"""Confirm a reserved worker restart only after sending its HTTP or MCP receipt."""

import json

from starlette.requests import Request

from ..schema import JobChunk

_RESERVATION = "app.restart"


def matches_reservation(result, restart_id):
    match result:
        case {"success": True, "answer": {"state": "reserved", "restart_id": received}}:
            return received == restart_id
        case _:
            return False


def _http_receipt(body, restart_id):
    if body.startswith(b"data: "):
        # Only the final event is sent after the reservation is recorded.
        if not body.endswith(b"\n\n"):
            return False
        event = JobChunk.model_validate_json(body.removeprefix(b"data: "), strict=True)
        return event.event == "done" and matches_reservation(event.data, restart_id)
    return matches_reservation(json.loads(body), restart_id)


def record_restart(request, result, *, matches=_http_receipt):
    if result.success and result.metadata.get("job") == "manage_service" and result.metadata.get("action") == "restart":
        if result.answer["state"] == "reserved":
            request.scope[_RESERVATION] = result.answer["restart_id"], matches
        return True
    return False


class RestartHandoff:
    def __init__(self, app, daemon):
        self.app = app
        self.daemon = daemon

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        receipt = None
        complete = False
        success = False

        async def send_response(message):
            nonlocal receipt, complete, success
            if message["type"] == "http.response.start":
                success = 200 <= message["status"] < 300
            # SSE reserves the replacement only when the final event becomes available.
            if success and receipt is None and _RESERVATION in scope:
                if await Request(scope, receive).is_disconnected():
                    success = False
                else:
                    receipt = bytearray()
            await send(message)
            if receipt is not None and message["type"] == "http.response.body":
                receipt.extend(message.get("body", b""))
                complete = not message.get("more_body")

        await self.app(scope, receive, send_response)
        # StreamingResponse can cancel its sending task as soon as the body ends.
        if not complete:
            return
        restart_id, matches = scope[_RESERVATION]
        try:
            confirmed = matches(receipt, restart_id)
        except (ValueError, RecursionError):
            # An incomplete or malformed reply cannot confirm a restart.
            return
        if confirmed:
            await self.daemon.confirm_restart(restart_id)
