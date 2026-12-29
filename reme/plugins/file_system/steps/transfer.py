"""Upload and download through a caller-supplied byte channel."""

import asyncio

from pydantic import Field

from reme_app import FlowError, Request, register
from reme.core.schema.file_path import RemeUri

from .base import FileSystemStep


class _TransferStep(FileSystemStep):
    def configured_scope(self, settings):
        if self.operation == "upload":
            settings = settings.model_copy(update={"read_paths": settings.write_paths})
        return super().configured_scope(settings)

    async def execute(self, ctx):
        self.ctx = ctx
        from reme.core.schema.file_path import RemePath

        from ..transfer.files import export, receive
        from ..transfer.stream import FILE, collect_stream, transfer_input

        channel = transfer_input.get()
        upload = self.operation == "upload"
        if channel is None:
            raise FlowError("invalid_request", "File transfers require a client byte channel")
        data = channel["data"]
        root = RemePath.parse(ctx.request.remefs_path)
        scope = await self.request_scope()
        if not scope.allows(root, write=upload):
            raise FlowError("forbidden", "Transfer path outside the authorized workspace")

        progress = {"remefs_path": str(root)}
        limits = self.file_system.limits
        if upload:
            ctx.metadata["transfer"] = progress
            async with asyncio.timeout(limits.max_timeout):
                channel["progress"] = progress
                media = channel["media"]
                if "stream" in channel:
                    limit = limits.max_file_bytes if media == FILE else limits.max_total_write_bytes
                    await collect_stream(channel["stream"], data, limit, channel["length"])
                async with self.file_system.files(scope=scope) as files:
                    await receive(files, root, media, data, ctx.request.overwrite, progress)
        else:
            async with self.file_system.files(scope=scope) as files:
                channel["media"] = await export(files, root, limits, data)
        return progress


class DownloadRequest(Request):
    remefs_path: RemeUri = Field(
        description="Full remefs:// URI.", json_schema_extra={"description_zh": "完整的 remefs:// URI。"}
    )


class UploadRequest(DownloadRequest):
    overwrite: bool = Field(
        default=False,
        description="Allow replacing an existing destination.",
        json_schema_extra={"description_zh": "允许替换已存在的目标文件。"},
    )


@register("fs_upload_step")
class UploadStep(_TransferStep):
    input_model = UploadRequest
    operation = "upload"


@register("fs_download_step")
class DownloadStep(_TransferStep):
    input_model = DownloadRequest
    operation = "download"
