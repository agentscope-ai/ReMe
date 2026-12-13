"""Upload and download through a caller-supplied byte channel."""

import asyncio

from ...core.registry import R
from ._base import FileSystemStep


class _TransferStep(FileSystemStep):
    @classmethod
    def configured_scope(cls, options):
        from ...components.file_system import CallScope

        upload = cls.operation == "upload"
        paths = options["write_paths" if upload else "read_paths"]
        return CallScope(read_paths=paths, write_paths=paths if upload else [])

    async def execute(self):
        from ...components.file_system.transfer import FILE, collect_stream, export, receive, transfer_input
        from ...schema.file_path import RemePath

        channel = transfer_input.get()
        upload = self.operation == "upload"
        if channel is None:
            raise ValueError("File transfers require a client byte channel")
        data = channel["data"]
        root = RemePath.parse(self.context["remefs_path"])
        scope = await self.request_scope()
        if not scope.allows(root, write=upload):
            raise ValueError("Transfer path outside the authorized workspace")

        response = self.context.response
        progress = {"remefs_path": str(root)}
        limits = self.file_system.limits
        if upload:
            response.metadata["transfer"] = progress
            async with asyncio.timeout(limits.max_timeout):
                channel["progress"] = progress
                media = channel["media"]
                if "stream" in channel:
                    limit = limits.max_file_bytes if media == FILE else limits.max_total_write_bytes
                    await collect_stream(channel["stream"], data, limit, channel["length"])
                async with self.file_system.files(scope=scope) as files:
                    await receive(files, root, media, data, self.context.get("overwrite", False), progress)
        else:
            async with self.file_system.files(scope=scope) as files:
                channel["media"] = await export(files, root, limits, data)
        response.answer = progress


@R.register("fs_upload_step")
class UploadStep(_TransferStep):
    operation = "upload"


@R.register("fs_download_step")
class DownloadStep(_TransferStep):
    operation = "download"
