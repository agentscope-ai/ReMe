"""File-native task discovery with explicit ownership of dynamic components."""

import asyncio

from .base import BaseAgentManager, TaskNotFoundError
from ._registry import RuntimeRegistry
from ..runtime.base import BaseAgentRuntime
from ..runtime.proactive import ProactiveAgentRuntime
from ...agent_wrapper import BaseAgentWrapper
from ....core.registry import R
from ....schema.event import Event
from ....schema.proactive_agent import (
    MARKDOWN_CHECK_TOOL,
    TIME_EVENT_SOURCE,
    ProactiveRuntimeDefaults,
    validate_runtime_names,
)
from ....schema.proactive_runtime import validate_binding_names
from ....utils.proactive_overview import OverviewState
from ....utils.async_utils import complete_in_thread, finish_cleanup
from ....utils.files.workspace_files import WorkspaceFiles


@R.register("local")
class LocalAgentManager(BaseAgentManager):
    """Borrow static runtimes and create, stop and close only dynamic children."""

    def __init__(
        self,
        runtimes=None,
        agent_wrapper="default",
        notification_target="Remy",
        runtime_defaults=None,
        allowed_job_tools=(MARKDOWN_CHECK_TOOL,),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.agent_wrapper = (
            self.bind(agent_wrapper, BaseAgentWrapper, optional=False)
            if isinstance(agent_wrapper, str)
            else agent_wrapper
        )
        self.notification_target = (
            self.bind(notification_target, BaseAgentRuntime, optional=False)
            if isinstance(notification_target, str)
            else notification_target
        )
        self.static_names = validate_runtime_names(runtimes) if runtimes else []
        for index, name in enumerate(self.static_names):
            setattr(self, f"_static_{index}", self.bind(name, BaseAgentRuntime, optional=False))
        self.runtime_defaults = ProactiveRuntimeDefaults.model_validate(runtime_defaults or {})
        self.allowed_job_tools = frozenset(validate_binding_names(allowed_job_tools))
        if not set(self.runtime_defaults.job_tools) <= self.allowed_job_tools:
            raise ValueError("Runtime defaults select disallowed Job tools")
        self.files = WorkspaceFiles(self.workspace_path)
        directory = self.app_context.app_config.reme_agent_dir if self.app_context else "reme_agents"
        self.registry = RuntimeRegistry(self.files, directory, self.logger)
        self.runtimes = {}
        self._dynamic = {}
        self._deleting = set()
        self.lock = asyncio.Lock()
        self.closed = True
        self.overview_state = OverviewState()

    def now(self):
        """Return application-local time using the configured timezone rules."""
        return self.notification_target.now()

    async def _start(self):
        self.overview_state.reset()
        self.overview_state.attach(self.app_context)
        self.runtimes = {name: getattr(self, f"_static_{index}") for index, name in enumerate(self.static_names)}
        if any(not isinstance(value, ProactiveAgentRuntime) for value in self.runtimes.values()):
            raise ValueError("AgentManager can only manage background Runtimes")
        self.closed = False
        try:
            await self.discover()
        except BaseException:
            await self._close()
            raise

    async def _close(self):
        self.closed = True
        self.overview_state.close()
        errors = []
        for runtime in reversed(list(self._dynamic.values())):
            try:
                await runtime.close()
            except Exception as exc:
                errors.append(exc)
        self._dynamic.clear()
        if errors:
            raise ExceptionGroup("Could not close dynamic Runtimes", errors)

    async def definition(self, agent_name, *, include_deleted=False):
        """Read the definition and reject changes to immutable runtime wiring."""
        if agent_name in self._deleting and not include_deleted:
            raise TaskNotFoundError(f"Task is being deleted: {agent_name}")
        return await asyncio.to_thread(self.registry.get, agent_name, include_deleted=include_deleted)

    def _check_open(self):
        if self.closed:
            raise RuntimeError("AgentManager is closed")

    def _build_runtime(self, definition, *, initial_task=None):
        return ProactiveAgentRuntime(
            name=definition.agent_name,
            agent_wrapper=self.agent_wrapper,
            notification_target=self.notification_target,
            app_context=self.app_context,
            initial_task=initial_task,
            **definition.model_dump(exclude={"agent_name", "created_at", "deleted_at", "interval_override"}),
        )

    async def _resolve_locked(self, definition, *, candidate=None):
        self._check_open()
        if not set(definition.job_tools) <= self.allowed_job_tools:
            raise ValueError("Task selects disallowed Job tools")
        if definition.agent_name not in self.runtimes:
            runtime = candidate or self._build_runtime(definition)
            try:
                await runtime.start()
            except BaseException:
                await runtime.close()
                raise
            self._dynamic[definition.agent_name] = runtime
            self.runtimes[definition.agent_name] = runtime
        runtime = self.runtimes[definition.agent_name]
        runtime.check_definition(definition)
        if runtime.retiring:
            raise TaskNotFoundError(f"Task is being deleted: {definition.agent_name}")
        return runtime

    async def resolve(self, agent_name):
        async with self.lock:
            definition = await self.definition(agent_name)
            return await self._resolve_locked(definition)

    async def discover(self):
        """Resolve a single registry scan into request-scoped runtimes and errors."""
        async with self.lock:
            definitions, issues = await asyncio.to_thread(self.registry.load)
            runtimes = {}
            for name, definition in definitions.items():
                try:
                    if name in self._deleting:
                        raise TaskNotFoundError(f"Task is being deleted: {name}")
                    runtimes[name] = await self._resolve_locked(definition)
                except (OSError, ValueError, RuntimeError) as exc:
                    issues[name] = str(exc)
            return definitions, runtimes, issues

    async def create(self, config):
        async with self.lock:
            self._check_open()
            agent, restored = await asyncio.to_thread(
                self.registry.prepare_create,
                config,
                self.now(),
                self.runtime_defaults.model_dump(),
            )
            if not set(agent.job_tools) <= self.allowed_job_tools:
                raise ValueError("Task selects disallowed Job tools")
            runtime = self.runtimes.get(agent.agent_name) or self._build_runtime(
                agent,
                initial_task=config.get("task_description"),
            )
            runtime.check_definition(agent)
            await runtime.initialize_task(config.get("task_description"))
            await complete_in_thread(self.registry.save, agent)
            runtime.retiring = False
            runtime = await self._resolve_locked(agent, candidate=runtime)
        return {
            "agent_name": agent.agent_name,
            "restored": restored,
            "task_path": self.to_workspace_relative(runtime.task_path),
        }

    async def update(self, agent_name, settings):
        async with self.lock:
            self._check_open()
            definition = await self.definition(agent_name)
            runtime = await self._resolve_locked(definition)
            patch = dict(settings)
            delay = patch.pop("next_delay_minutes", None)
            async with runtime.schedule_lock:
                override = await runtime.manual_interval_override(definition, delay) if delay is not None else None
                definition = await complete_in_thread(
                    self.registry.update,
                    agent_name,
                    patch,
                    self.now(),
                    interval_override=override,
                )
                runtime.next_trigger(definition)
        return await self.status(agent_name)

    async def delete(self, agent_name):
        async with self.lock:
            runtime = await self._resolve_locked(await self.definition(agent_name))
            self._deleting.add(agent_name)
            runtime.retiring = True
        try:
            await runtime.stop_work()
            async with self.lock:
                await complete_in_thread(self.registry.delete, agent_name, self.now())
                if agent_name in self._dynamic:
                    try:
                        await finish_cleanup(runtime.close())
                    finally:
                        self._dynamic.pop(agent_name, None)
                        self.runtimes.pop(agent_name, None)
        except BaseException:
            runtime.retiring = False
            raise
        finally:
            self._deleting.discard(agent_name)
        return {"agent_name": agent_name, "deleted": True, "files_retained": True}

    async def append_events(self, agent_name, events, *, source_ref=None):
        events = [Event.model_validate(value) for value in events]
        if any(value.source == TIME_EVENT_SOURCE for value in events):
            raise ValueError("time is a reserved framework source")
        async with self.lock:
            runtime = await self._resolve_locked(await self.definition(agent_name))
            identifiers = await runtime.append(events, source_ref=source_ref)
        return {"agent_name": agent_name, "event_ids": identifiers}

    async def manage_projects(self, request):
        """Read-modify-write one mapping under the same lock as all runtime edits."""
        async with self.lock:
            self._check_open()
            definition = await self.definition(request.agent_name)
            await self._resolve_locked(definition)
            if definition.memory_scope != "project":
                raise ValueError("Project mapping requires memory_scope=project")
            projects = dict(definition.projects)
            if request.expected_projects is not None and request.expected_projects != projects:
                raise ValueError("Project mapping changed; read it again before updating")
            if request.action == "upsert":
                projects[request.project_name] = request.paths
            elif request.action == "delete":
                projects.pop(request.project_name, None)
            if request.action != "list":
                definition = await complete_in_thread(
                    self.registry.update,
                    request.agent_name,
                    {"projects": projects},
                    self.now(),
                )
            return {"agent_name": request.agent_name, "projects": definition.projects}

    async def status(self, agent_name):
        """Read operational settings and state from the Runtime owners."""
        runtime = await self.resolve(agent_name)
        return await runtime.status()
