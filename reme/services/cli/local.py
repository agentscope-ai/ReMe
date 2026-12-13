"""Execute one configured Job without constructing a server."""

import json
import sys
from contextlib import aclosing

from ...components.client.base import display_chunks
from ...components.client.transfer import TransferError, transfer
from ...constants import FILE_TRANSFER_JOBS
from ...core.application import Application
from ...jobs import StreamJob


async def run_local(app: Application, name: str, arguments: dict) -> None:
    """Keep the workspace and execution resources alive through the last output."""
    async with app:
        job = app.get_enabled_job(name)
        if name in FILE_TRANSFER_JOBS:
            try:
                receipt = await transfer(name, job=job, **arguments)
            except TransferError as exc:
                raise SystemExit(str(exc)) from None
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
            return
        if isinstance(job, StreamJob):
            try:
                async with aclosing(app.run_stream_job(name, **arguments)) as chunks:
                    async for text in display_chunks(chunks):
                        print(text, end="", flush=True)
                print()
            except RuntimeError as exc:
                print(exc, file=sys.stderr)
                raise SystemExit(1) from exc
            return
        result = await app.run_job(name, **arguments)
        output = sys.stdout if result.success else sys.stderr
        answer = result.answer
        print(answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False, indent=2), file=output)
        if app.config.service.show_metadata and result.metadata:
            print(json.dumps(result.metadata, ensure_ascii=False), file=output)
        if not result.success:
            raise SystemExit(1)
