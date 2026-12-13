"""Service selection, Job publication and application lifespan."""

import json
import os
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from ..constants import REME_API_TOKEN, REME_SERVICE_INFO, normalize_connect_host
from ..core.component import ComponentMixin
from ..core.job_scope import visible_jobs
from ..enumeration import ComponentEnum
from ..jobs import BaseJob
from .banner import print_logo

if TYPE_CHECKING:
    from ..core.application import Application


class BaseService(ComponentMixin, ABC):
    """A host for an application, outside its graph of managed components."""

    component_type = ComponentEnum.SERVICE

    def __init__(self, *, api_token: str | None = None, **kwargs):
        if "jobs" in kwargs:
            raise TypeError("Configure the Job allowlist in ApplicationConfig.service.jobs")
        super().__init__(**kwargs)
        self.api_token = os.getenv(REME_API_TOKEN, "") if api_token is None else api_token

    @abstractmethod
    async def serve(self, app: "Application") -> None:
        """Run the transport until shutdown."""

    @abstractmethod
    def add_job(self, job: BaseJob) -> bool:
        """Publish one Job, returning False for unsupported execution types."""

    def add_jobs(self, app: "Application") -> None:
        """A configured allowlist must resolve completely before serving."""
        requested = app.config.service.jobs
        visible = set(visible_jobs(app.context))
        if requested is not None:
            selected = set(requested)
            if missing := selected.difference(app.context.jobs):
                raise KeyError(f"Service jobs not found: {', '.join(sorted(missing))}")
            if unavailable := selected.difference(visible):
                raise ValueError(f"Service jobs are not enabled for serving: {', '.join(sorted(unavailable))}")
        for name, job in app.context.jobs.items():
            if name not in visible:
                continue
            if not self.add_job(job) and requested is not None:
                raise TypeError(f"Service does not support job: {name}")

    def _lifespan(self, app: "Application", host: str | None = None, port: int | None = None):
        """Publish only a real network address, for the lifetime of this host."""

        @asynccontextmanager
        async def lifespan(_):
            async with app:
                if host is None:
                    yield
                    return
                previous = os.environ.get(REME_SERVICE_INFO)
                os.environ[REME_SERVICE_INFO] = json.dumps({"host": normalize_connect_host(host), "port": port})
                try:
                    yield
                finally:
                    if previous is None:
                        os.environ.pop(REME_SERVICE_INFO, None)
                    else:
                        os.environ[REME_SERVICE_INFO] = previous

        return lifespan


def create_service(app: "Application", *, api_token: str | None = None) -> BaseService:
    """Construct the selected host from this application's isolated registry."""
    config = app.config.service
    if not config.backend:
        raise ValueError("A service backend is required to serve an application")
    cls = app.context.registry.get(ComponentEnum.SERVICE, config.backend)
    if cls is None:
        raise ValueError(f"Unregistered service backend: {config.backend!r}")
    if not issubclass(cls, BaseService):
        raise TypeError(f"Expected a BaseService implementation for {config.backend!r}")
    options = config.model_dump(exclude={"jobs", "cli_aliases", "show_metadata", "api_token", "app_context"})
    service = cls(app_context=app.context, api_token=api_token, **options)
    if app.config.enable_logo and getattr(service, "transport", None) != "stdio":
        print_logo(app.config, service)
    return service
