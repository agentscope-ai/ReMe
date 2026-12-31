"""ReMe HTTP file transfer handling."""

from ..schema.file_transfer import FILE_TRANSFER_JOBS


async def response(app, job, request, caller):
    if job.full_name in FILE_TRANSFER_JOBS:
        from reme.plugins.file_system.transfer.http import transfer_response

        return await transfer_response(app, job, request, caller)
    return None
