import asyncio
import logging
import re
from contextlib import AsyncExitStack
from types import ModuleType
from typing import ClassVar

from ..._version import __version__
from ..jobs.executor import JobManager
from ..schema import FlowError
from ..schema.config import RuntimeConfig
from ..schema.job import uid
from .access.policy import Caller, current_caller
from .events import EventBus
from .graph import ComponentGraph
from .schedules import Schedules


class Application:
    app_name = "application"
    version = __version__
    defaults: str | None = None
    default_port = 8080
    launch_env: ClassVar[tuple[str, ...]] = ()
    logo = ""
    web_assets: str | None = None
    config_model: ClassVar[type[RuntimeConfig]] = RuntimeConfig
    backends: ClassVar[tuple[ModuleType, ...]] = ()
    # Qualified Jobs and arguments that must stay on the client when resolving a short name.
    cli_local_fields: ClassVar[dict[str, tuple[str, ...]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", cls.app_name):
            raise ValueError("invalid app_name")

    @classmethod
    def plugin_group(cls) -> str:
        return cls.app_name.replace("-", "_") + ".plugins"

    @classmethod
    def env_prefix(cls) -> str:
        return cls.app_name.replace("-", "_").upper()

    @classmethod
    def cli(cls):
        from ..services import run_cli

        return run_cli(cls)

    @classmethod
    def configure(cls, merged, registry):
        """Apply application-owned validation and derived bindings before schema validation."""

    async def http_response(self, job, request, caller):
        return None

    def mcp_result(self, job, response):
        return None

    @classmethod
    def mcp_enabled(cls, full_name: str) -> bool:
        """Restrict MCP publication of a job by its source-qualified name."""
        return True

    @classmethod
    async def cli_transfer(cls, job, params, *, app=None, client=None):
        """Handle a native file transfer after resolving the job and its visibility."""
        return None

    @classmethod
    def cli_render(cls, job, result, options):
        return False

    @classmethod
    def stdin_field(cls, job, params):
        return None

    @classmethod
    def task_sequences(cls, registry):
        return {}

    @classmethod
    def task_inputs(cls, config):
        """Select the resolved settings that affect independent task results."""
        # Host-specific options and data paths affect results. Daemon identity and logs do not.
        inputs = {key: value for key, value in config.items() if key not in RuntimeConfig.model_fields}
        inputs["components"] = config["components"]
        inputs["language"] = config["language"]
        inputs["workspace"] = {k: v for k, v in config["workspace"].items() if k not in {"instance", "state_root"}}
        return inputs

    @classmethod
    def validate_config(cls, config, paths):
        """Check host-specific constraints after resolving the deployment paths."""

    @classmethod
    def plan(cls, config, managed=False, **options):
        from ..config.plan import compile_plan

        return compile_plan(cls, config, managed, **options)

    def __init__(
        self,
        *,
        logger=None,
        borrowed=None,
        daemon_client=None,
        worker_id=None,
        scheduler=False,
        launch=None,
        scope=None,
        lazy_components=False,
        runtime_plan=None,
        **config,
    ):
        if runtime_plan is None:
            plan = self.plan(config, daemon_client is not None, launch=launch, borrowed=borrowed)
        else:
            if config:
                raise ValueError("cannot override a compiled plan")
            plan = runtime_plan.for_application(type(self))
        self.runtime_plan = plan
        self.registry, self.config, self.plugins, self.paths = (
            plan.registry,
            plan.config,
            plan.plugins,
            plan.paths,
        )
        self.logger = logger if logger is not None else logging.getLogger(self.app_name)
        self.worker_id = worker_id or uid()
        self.scheduler = scheduler
        self.started = False
        self._lock = asyncio.Lock()
        self.scope = scope or Caller()
        self.events = EventBus(self.app_name)
        self.daemon = daemon_client
        borrowed = dict(borrowed or {})
        if self.daemon:
            borrowed["daemon_client"] = {"default": self.daemon}
        self.graph = ComponentGraph(self, borrowed, lazy=lazy_components)
        self.schedules = Schedules(self)
        self.job_manager = JobManager(self)

    async def start(self):
        async with self._lock:
            if self.started:
                return
            try:
                await self._start()
                self.started = True
            except BaseException as original:
                try:
                    await self._close()
                except BaseException as error:
                    original.add_note(f"Application shutdown failed during startup rollback: {error!r}")
                raise

    async def _start(self):
        await self.graph.start()
        if self.scheduler:
            await self.job_manager.start()

    async def _close(self):
        self.started = False
        # Keep shutdown in the caller's task. A component can own resources
        # bound to that task, including an open file session.
        async with AsyncExitStack() as stack:
            stack.push_async_callback(self.graph.close)
            stack.push_async_callback(self.events.close)
            await self.job_manager.close()

    async def close(self):
        async with self._lock:
            await self._close()

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *exc):
        await self.close()

    def component_names(self, kind: str) -> tuple[str, ...]:
        return self.graph.names(kind)

    async def component(self, kind: str, name: str = "default"):
        if not self.started:
            raise FlowError("not_started")
        component = await self.graph.get(kind, name)
        if not self.started:
            raise FlowError("not_started")
        return component

    def _caller(self) -> Caller:
        if not self.started:
            raise FlowError("not_started")
        return current_caller.get() or self.scope

    async def call(self, job_name: str, /, **arguments):
        return await self.job_manager.call(job_name, arguments, self._caller())

    def stream(self, job_name: str, /, **arguments):
        caller = self._caller()
        job = self.job_manager.get_visible(job_name, caller)
        if job is None:
            raise FlowError("not_found")
        return job.stream(arguments, caller)
