"""Confirm a reserved worker restart only after sending its HTTP or MCP receipt."""

import json
from contextlib import suppress

from starlette.requests import Request

from ..schema import JobChunk

_RESERVATION = "app.restart"


def matches_reservation(result, restart_id):
    match result:
        case {"success": True, "answer": {"state": "reserved", "restart_id": received}}:
            return received == restart_id
    return False


def _http_receipt(body, restart_id):
    if not body.startswith(b"data: "):
        return matches_reservation(json.loads(body), restart_id)
    event = JobChunk.model_validate_json(body.removeprefix(b"data: "), strict=True)
    return body.endswith(b"\n\n") and event.event == "done" and matches_reservation(event.data, restart_id)


def record_restart(request, result, *, matches=_http_receipt):
    metadata = result.metadata
    if not result.success or metadata.get("job") != "manage_service" or metadata.get("action") != "restart":
        return False
    if result.answer["state"] == "reserved":
        request.scope[_RESERVATION] = result.answer["restart_id"], matches
    return True


class RestartHandoff:
    def __init__(self, app, daemon):
        self.app = app
        self.daemon = daemon

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        success = False
        body = bytearray()
        delivered = None

        async def send_response(message):
            nonlocal success, delivered
            if message["type"] == "http.response.start":
                success = 200 <= message["status"] < 300
            # SSE records the reservation just before sending the final event.
            if not success or _RESERVATION not in scope or message["type"] != "http.response.body":
                return await send(message)
            if await Request(scope, receive).is_disconnected():
                success = False
                return await send(message)
            await send(message)
            body.extend(message.get("body", b""))
            if message.get("more_body"):
                return
            restart_id, matches = scope[_RESERVATION]
            with suppress(ValueError, RecursionError):
                if matches(body, restart_id):
                    delivered = restart_id

        await self.app(scope, receive, send_response)
        # StreamingResponse can cancel its sending task as soon as the body ends.
        if delivered:
            await self.daemon.confirm_restart(delivered)
