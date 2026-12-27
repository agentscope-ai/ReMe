"""Share a bounded byte channel for the duration of a transfer Job."""

from contextvars import ContextVar
from tempfile import SpooledTemporaryFile

from reme.app.utils.concurrency import complete_in_thread

FILE = "application/octet-stream"
DIRECTORY = "application/zip"
transfer_input = ContextVar("reme_transfer_input", default=None)


async def run_transfer(job, channel, **kwargs):
    token = transfer_input.set(channel)
    try:
        return await job(**kwargs)
    finally:
        transfer_input.reset(token)


def spool():
    return SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b")


async def chunks(stream):
    stream.seek(0)
    while block := await complete_in_thread(stream.read, 65536):
        yield block


class TransferLengthError(ValueError):
    """The declared or received byte count violates the transfer limit."""


async def collect_stream(read, output, limit, expected):
    if expected is not None and (not expected.isascii() or not expected.isdecimal() or int(expected) > limit):
        raise TransferLengthError("Invalid or oversized transfer length")
    async for block in read:
        if output.tell() + len(block) > limit:
            raise TransferLengthError("Transfer limit exceeded")
        await complete_in_thread(output.write, block)
    if expected is not None and output.tell() != int(expected):
        raise TransferLengthError("Incomplete transfer")
