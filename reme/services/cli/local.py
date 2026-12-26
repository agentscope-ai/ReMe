"""Execute one configured Job without constructing a server."""

import json
import sys
from contextlib import aclosing, asynccontextmanager

from ...components.client.base import display_chunks
from ...components.client.transfer import transfer
from ...constants import FILE_TRANSFER_JOBS
from ...core.application import Application
from ...core.job_scope import is_exposed_job
from ...jobs import StreamJob
from ...schema.file_system_error import FileSystemError
from .output import json_requested, transfer_error, write_response


@asynccontextmanager
async def _local_job(app: Application, name: str):
    """Run one Job without launching unrelated collectors or background services."""
    job = app.get_enabled_job(name)
    if not is_exposed_job(job):
        raise ValueError(f"Job '{name}' is internal and cannot be called from the CLI")
    schedule = app.context.schedule_cron
    try:
        app.context.schedule_cron = False
        async with app:
            yield job
    finally:
        app.context.schedule_cron = schedule


async def run_local(app: Application, name: str, arguments: dict) -> None:
    """Keep the workspace and execution resources alive through the last output."""
    async with _local_job(app, name) as job:
        arguments = dict(arguments)
        as_json = json_requested(arguments)
        show_metadata = arguments.pop("show_metadata", app.config.service.show_metadata)
        if name in FILE_TRANSFER_JOBS:
            try:
                receipt = await transfer(name, job=job, **arguments)
            except (ValueError, OSError, FileSystemError) as exc:
                raise SystemExit(transfer_error(exc)) from None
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
        write_response(result.model_dump(mode="json"), show_metadata=show_metadata, as_json=as_json)
