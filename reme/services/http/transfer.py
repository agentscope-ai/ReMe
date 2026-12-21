"""HTTP byte transport for the registered FileSystem Jobs."""

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from ...components.file_system.transfer import DIRECTORY, FILE, chunks, run_transfer, spool
from ...core.job_scope import is_tool_job, service_tool_scope
from ...schema.response import JOB_ERROR_METADATA_KEY
from .routes import http_arguments


class DownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    remefs_path: str


def register_transfer(api, job, registered_names, injected):
    # The local MCP bridge discovers transfers from HTTP, outside the server's MCP catalog.
    extra = {"x-reme-enable-tool": is_tool_job(job), "x-reme-language": job.language}

    async def run(channel, **arguments):
        with service_tool_scope(registered_names):
            return await run_transfer(job, channel, **http_arguments(arguments, injected))

    if job.name == "upload":

        @api.post("/upload", description=job.description, openapi_extra=extra)
        async def upload(request: Request, remefs_path: str, overwrite: bool = False):
            media = request.headers.get("content-type", "").split(";")[0]
            if media not in (FILE, DIRECTORY):
                raise HTTPException(415, "Expected a file or STORE directory archive")
            with spool() as data:
                channel = {
                    "media": media,
                    "data": data,
                    "stream": request.stream(),
                    "length": request.headers.get("content-length"),
                }
                result = await run(channel, remefs_path=remefs_path, overwrite=overwrite)
                if result.metadata.get(JOB_ERROR_METADATA_KEY, {}).get("type") == "TransferLengthError":
                    raise HTTPException(413, result.answer)
                return result

    else:

        @api.post("/download", description=job.description, openapi_extra=extra)
        async def download(request: DownloadRequest):
            data = spool()
            channel = {"data": data}
            try:
                result = await run(channel, **request.model_dump())
                if not result.success:
                    raise HTTPException(400, result.answer)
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
