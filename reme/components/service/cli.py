"""CLI service: run one configured job locally, then exit."""

import asyncio
import json
import sys
from typing import TYPE_CHECKING, Any

from ...constants import FILE_TRANSFER_JOBS
from ...core.registry import R
from ..job import BaseJob, StreamJob
from .base import BaseService

if TYPE_CHECKING:
    from ...core.application import Application


@R.register("cli")
class CliService(BaseService):
    """Execute a single job through the normal application lifecycle without serving a port."""

    def __init__(
        self,
        job: str = "",
        job_args: dict[str, Any] | None = None,
        show_metadata: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.job = job
        self.job_args = job_args or {}
        self.show_metadata = show_metadata

    def build_service(self, app: "Application") -> None:
        """No network framework is needed for local CLI execution."""
        self.service = None

    def add_job(self, job: BaseJob) -> bool:
        """CLI execution does not register jobs; Application already owns them."""
        return False

    def start_service(self, app: "Application") -> None:
        """Run the configured job once and print the same human-facing answer style as CLI clients."""
        asyncio.run(self._run_job(app))

    def run_app(self, app: "Application") -> None:
        """Bypass BaseService.add_jobs(), which is only meaningful for serving protocols."""
        self.build_service(app)
        self.start_service(app)

    async def _run_job(self, app: "Application") -> None:
        if not self.job:
            raise ValueError("cli service requires service.job")

        await app.start()
        try:
            if self.job in FILE_TRANSFER_JOBS:
                from ..client.transfer import TransferError, transfer

                job = app._get_enabled_job(self.job)
                try:
                    result = await transfer(self.job.removeprefix("reme_"), job=job, **self.job_args)
                except TransferError as exc:
                    raise SystemExit(str(exc)) from None
                print(self._format_response(result, None))
                return
            job = app.context.jobs.get(self.job)
            if isinstance(job, StreamJob):
                from ..client.base import display_chunks

                try:
                    async with job.stream(**self.job_args) as chunks:
                        async for text in display_chunks(chunks):
                            print(text, end="", flush=True)
                    print()
                except RuntimeError as exc:
                    print(exc, file=sys.stderr)
                    raise SystemExit(1) from exc
                return
            response = await app.run_job(self.job, **self.job_args)
            output = self._format_response(response.answer, response.metadata)
            if response.success:
                print(output)
            else:
                print(output, file=sys.stderr)
                raise SystemExit(1)
        finally:
            await app.close()

    def _format_response(self, answer: Any, metadata: dict | None) -> str:
        if not isinstance(answer, str):
            answer = json.dumps(answer, ensure_ascii=False, indent=2)
        parts = [answer]
        if self.show_metadata and metadata:
            parts.append(json.dumps(metadata, ensure_ascii=False))
        return "\n".join(parts)
