"""HTTP byte transport for the registered FileSystem Jobs."""

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from ...schema.response import JOB_ERROR_METADATA_KEY
from ..file_system.transfer import DIRECTORY, FILE, chunks, run_transfer, spool


class DownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    remefs_path: str


def register_transfer(api, job):
    if job.name == "reme_upload":

        @api.post("/reme_upload")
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
                result = await run_transfer(job, channel, remefs_path=remefs_path, overwrite=overwrite)
                if result.metadata.get(JOB_ERROR_METADATA_KEY, {}).get("type") == "TransferLengthError":
                    raise HTTPException(413, result.answer)
                return result

    else:

        @api.post("/reme_download")
        async def download(request: DownloadRequest):
            data = spool()
            channel = {"data": data}
            try:
                result = await run_transfer(job, channel, **request.model_dump())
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
