import asyncio
import logging
import re
from contextlib import AsyncExitStack
from types import ModuleType
from typing import TYPE_CHECKING, ClassVar

from .._version import __version__
from ..schema import FlowError
from ..schema.common import uid
from ..schema.config import RuntimeConfig
from .access import Caller, check_application, current_caller

if TYPE_CHECKING:
    from fastmcp.tools import ToolResult
    from starlette.responses import Response as HTTPResponse

    from ..task import BaseTask
    from .agent_tools import BoundTool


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
    def select_preset(cls, options: dict) -> str | None:
        """Select the deployment to use when no config was requested."""
        return "default" if cls.defaults else None

    @classmethod
    def select_plugins(cls, names: list[str]) -> list[str]:
        """Select plugins before activation, preserving explicit empty lists."""
        return names

    @classmethod
    def configure(cls, merged, assembly):
        """Apply application-owned validation and derived bindings before schema validation."""

    @classmethod
    def register_routes(cls, routes):
        """Declare fixed HTTP and WebSocket routes using unbound async instance methods."""

    async def http_response(self, job, request, caller) -> "HTTPResponse | None":
        return None

    def bind_agent_tool(self, tool: "BoundTool") -> "BoundTool":
        """Return the granted tool or specialize its description, parameters and handler."""
        return tool

    def mcp_result(self, job, response) -> "ToolResult | None":
        return None

    @classmethod
    def mcp_enabled(cls, full_name: str) -> bool:
        """Restrict MCP publication of a job by its source-qualified name."""
        return True

    @classmethod
    async def cli_transfer(cls, job, params, *, app=None, client=None) -> dict | None:
        """Handle a native file transfer after resolving the job and its visibility."""
        return None

    @classmethod
    def cli_render(cls, job, result, options) -> bool:
        return False

    @classmethod
    def stdin_field(cls, job, params) -> str | None:
        return None

    @classmethod
    def task_inputs(cls, task: "type[BaseTask]", config, paths) -> dict:
        """Select inputs for the registered task class and its children."""
        return {}

    @classmethod
    def validate_config(cls, config, paths, *, registry, mode):
        """Check host-specific constraints after resolving the deployment paths."""

    @classmethod
    def plan(cls, config, managed=False, **options):
        from ..config.compiler import compile_plan

        return compile_plan(cls, config, managed, **options)

    def __init__(
        self,
        *,
        logger=None,
        daemon_client=None,
        worker_id=None,
        scheduler=False,
        launch=None,
        scope=None,
        lazy_components=False,
        runtime_plan=None,
        **config,
    ):
        from ..jobs.executor import JobManager
        from .component_graph import ComponentGraph
        from .events import EventBus
        from .schedules import Schedules

        if daemon_client is not None and not daemon_client.is_started:
            raise ValueError("daemon_client must already be running")
        if runtime_plan is None:
            plan = self.plan(config, daemon_client is not None, launch=launch)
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
        self._drained = False
        self.started = False
        self._lock = asyncio.Lock()
        self.scope = scope or Caller()
        self.events = EventBus(self.app_name)
        self.daemon = daemon_client
        self.graph = ComponentGraph(self, lazy=lazy_components)
        self.schedules = Schedules(self)
        self.job_manager = JobManager(self)

    @property
    def drained(self) -> bool:
        return self._drained

    @drained.setter
    def drained(self, value: bool):
        if value != self._drained:
            self._drained = value
            self.schedules.refresh()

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
        self.events.open()
        await self.graph.start()
        if self.scheduler:
            await self.schedules.restore()
            self.schedules.start()

    async def _close(self):
        self.started = False
        # Keep shutdown in the caller's task. A component can own resources
        # bound to that task, including an open file session.
        async with AsyncExitStack() as stack:
            stack.push_async_callback(self.graph.close)
            stack.push_async_callback(self.events.close)
            stack.push_async_callback(self.job_manager.close)
            await self.schedules.close()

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

    def loaded_component(self, kind: str, name: str = "default"):
        """Read an assembled instance without creating or starting it."""
        check_application(self)
        return self.graph.loaded_component(kind, name)

    async def component(self, kind: str, name: str = "default"):
        if not self.started:
            raise FlowError("not_started")
        check_application(self)
        component = await self.graph.get(kind, name)
        if not self.started:
            raise FlowError("not_started")
        return component

    def _caller(self) -> Caller:
        if not self.started:
            raise FlowError("not_started")
        check_application(self)
        return current_caller.get() or self.scope

    async def call(self, job_name: str, /, **arguments):
        return await self.job_manager.call(job_name, arguments, self._caller())

    def stream(self, job_name: str, /, **arguments):
        return self.job_manager.stream(job_name, arguments, self._caller())
