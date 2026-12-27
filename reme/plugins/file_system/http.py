"""Binary HTTP transport for authorized file-system Jobs."""

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter, ValidationError

from reme.app import FlowError

from .transfer import DIRECTORY, FILE, chunks, run_transfer, spool


async def transfer_response(app, job, request, caller):
    async def run(**arguments):
        return await app.job_manager.call_visible(job, arguments, caller)

    if job.full_name == "file-system.upload":
        media = request.headers.get("content-type", "").split(";")[0]
        if media not in (FILE, DIRECTORY):
            raise HTTPException(415, "Expected a file or STORE directory archive")
        params = dict(request.query_params)
        try:
            if "overwrite" in params:
                params["overwrite"] = TypeAdapter(bool).validate_python(params["overwrite"])
        except ValidationError:
            raise FlowError("invalid_request") from None
        job.parse(params)
        with spool() as data:
            channel = {
                "media": media,
                "data": data,
                "stream": request.stream(),
                "length": request.headers.get("content-length"),
            }
            return await run_transfer(run, channel, **params)

    try:
        params = await request.json()
    except ValueError:
        raise FlowError("invalid_request") from None
    if not isinstance(params, dict):
        raise FlowError("invalid_request")
    job.parse(params)
    data = spool()
    channel = {"data": data}
    try:
        result = await run_transfer(run, channel, **params)
        if not result.success:
            raise HTTPException(400, result.metadata["error"])
        return TransferResponse(data, media_type=channel["media"])
    except BaseException:
        data.close()
        raise


class TransferResponse(StreamingResponse):
    """Keep the checked archive alive until the HTTP client finishes or disconnects."""

    def __init__(self, data, *, media_type):
        self.data = data
        super().__init__(chunks(data), media_type=media_type, headers={"Content-Length": str(data.tell())})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.data.close()
