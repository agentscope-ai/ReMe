"""Base class for services that expose jobs over a network protocol."""

import json
import os
from abc import abstractmethod
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from ...constants import REME_SERVICE_INFO, normalize_connect_host
from ...core.component import BaseComponent
from ...core.job_scope import visible_jobs
from ...enumeration import ComponentEnum
from ..job.base import BaseJob

if TYPE_CHECKING:
    from ...core.application import Application


class BaseService(BaseComponent):
    """Skeleton for services (HTTP, MCP, ...) that turn jobs into endpoints or tools."""

    component_type = ComponentEnum.SERVICE

    def __init__(self, jobs: list[str] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.jobs: set[str] | None = set(jobs) if jobs is not None else None
        # Underlying framework instance (FastAPI, FastMCP, ...); populated by build_service().
        self.service = None

    # ----- Subclass contract ---------------------------------------------

    @abstractmethod
    def build_service(self, app: "Application") -> None:
        """Instantiate and configure the underlying server framework."""

    @abstractmethod
    def add_job(self, job: BaseJob) -> bool:
        """Register a single job as a callable endpoint or tool.

        Returns True when the job is exposed, False when the service intentionally
        skips it (for example, unsupported job types).
        """

    @abstractmethod
    def start_service(self, app: "Application") -> None:
        """Block on serving requests until shutdown."""

    def finalize_service(self, app: "Application") -> None:
        """Register routes that must be added after every configured job."""

    # ----- Shared helpers ------------------------------------------------

    def _lifespan(self, app: "Application", host: str, port: int):
        """Build an async-context lifespan that brackets the server with app start/close.

        Publishes a connectable address via the REME_SERVICE_INFO environment variable
        so in-process clients can discover the service even when it binds a wildcard.
        """

        @asynccontextmanager
        async def lifespan(_):
            await app.start()
            try:
                advertised_host = normalize_connect_host(host)
                service_info = json.dumps({"host": advertised_host, "port": port})
                os.environ[REME_SERVICE_INFO] = service_info
                self.logger.info(f"{self.name} started: {REME_SERVICE_INFO}={service_info}")
                yield
            finally:
                await app.close()

        return lifespan

    def add_jobs(self, app: "Application") -> None:
        """Register service-enabled jobs, optionally restricted by the configured whitelist."""
        if self.jobs is not None:
            missing = sorted(self.jobs.difference(app.context.jobs))
            if missing:
                raise KeyError(f"Service jobs not found: {', '.join(missing)}")
            disabled = sorted(
                name
                for name in self.jobs
                if not app.context.jobs[name].enabled or not app.context.jobs[name].enable_serve
            )
            if disabled:
                raise ValueError(f"Service jobs are not enabled for serving: {', '.join(disabled)}")

        exposed = set(visible_jobs(app.context, self))
        for name, job in app.context.jobs.items():
            if name not in exposed:
                continue
            try:
                added = self.add_job(job)
            except Exception as e:
                if self.jobs is not None:
                    raise
                self.logger.error(f"Failed to add job {name}: {e}")
                continue
            if added:
                self.logger.info(f"Added job: {name}")
            elif self.jobs is not None:
                raise TypeError(f"Service does not support job: {name}")
            else:
                self.logger.warning(f"Skipped job: {name}")

    def run_app(self, app: "Application") -> None:
        """Build the service, register jobs, then start serving (blocking)."""
        self.build_service(app)
        self.add_jobs(app)
        self.finalize_service(app)
        self.start_service(app)
