"""Upload and download Steps for binary adapters."""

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
        from ...components.file_system.transfer import (
            FILE,
            collect_stream,
            export,
            receive,
            transfer_input,
        )
        from ...schema.file_path import RemePath

        channel = transfer_input.get()
        if channel is None:
            raise ValueError("File transfers require a binary transfer adapter")
        root = RemePath.parse(self.context["remefs_path"])
        upload = self.operation == "upload"
        scope = await self.request_scope()
        if not scope.allows(root, write=upload):
            raise ValueError("Transfer path outside the authorized workspace")
        response = self.context.response
        progress = {"remefs_path": str(root)}
        if upload:
            overwrite = self.context.get("overwrite", False)
            if type(overwrite) is not bool:
                raise ValueError("overwrite must be a boolean")
            channel["progress"] = response.metadata["transfer"] = progress
            limits = self.file_system.limits
            async with asyncio.timeout(limits.max_timeout):
                if "stream" in channel:
                    limit = limits.max_file_bytes if channel["media"] == FILE else limits.max_total_write_bytes
                    await collect_stream(channel["stream"], channel["data"], limit, channel["length"])
                async with self.file_system.files(scope=scope) as files:
                    await receive(files, root, channel["media"], channel["data"], overwrite, progress)
        else:
            async with self.file_system.files(scope=scope) as files:
                channel["media"] = await export(files, root, self.file_system.limits, channel["data"])
        response.answer = progress
        return response


@R.register("fs_upload_step")
class UploadStep(_TransferStep):
    operation = "upload"


@R.register("fs_download_step")
class DownloadStep(_TransferStep):
    operation = "download"
