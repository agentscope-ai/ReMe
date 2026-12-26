"""Main application entry point."""

import asyncio
import errno
import os
from collections.abc import Mapping
from contextlib import AsyncExitStack, ExitStack, suppress
from pathlib import Path
from typing import Any, AsyncGenerator, TypeVar

from .._version import __version__
from ..constants import WORKSPACE_LOCK_FILE
from ..enumeration import ComponentEnum, ComponentType, component_type_name
from ..jobs import BackgroundJob, BaseJob, CronJob, StreamJob
from ..config.prepare import prepare_context
from ..schema import ComponentConfig, JobConfig, Response, StreamChunk
from ..utils.concurrency import finish_cleanup
from ..utils.logging import get_logger
from .component import BaseComponent
from .graph import topological_order

T = TypeVar("T", bound=BaseComponent)


class WorkspaceInUse(RuntimeError):
    """Another application holds the workspace lock."""


class Application(BaseComponent):
    """Wires components from config and runs jobs against them."""

    def __init__(self, *, _context=None, **kwargs) -> None:
        self.context = _context or prepare_context(kwargs)
        self._started_components: list[BaseComponent] = []
        self._component_mutation_lock = asyncio.Lock()

        self._workspace_locks = ExitStack()
        super().__init__()
        self._init_components()
        self._init_jobs()

    @property
    def config(self):
        """Typed view onto the application config held by the context."""
        return self.context.app_config

    # ----- Wiring (called once during __init__) --------------------------

    def check_workspace_available(self, root: Path) -> None:
        """Probe another workspace without creating files or retaining ownership."""
        if self.is_started and root.exists() and root.samefile(self.config.workspace_dir):
            return
        with ExitStack() as probe, suppress(FileNotFoundError):
            self._acquire_workspace(root, probe, create=False)

    @staticmethod
    def _acquire_workspace(root: Path, locks: ExitStack, *, create: bool) -> None:
        """Let the OS release ownership even if a worker exits abruptly."""
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        if create:
            root.mkdir(parents=True, exist_ok=True)
            flags |= os.O_CREAT
        fd = os.open(root / WORKSPACE_LOCK_FILE, flags, 0o600)
        locks.callback(os.close, fd)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise WorkspaceInUse(f"Workspace already in use: {root}") from exc
            raise

    def _init_components(self) -> None:
        """Instantiate every component declared under config.components."""
        for ctype, group in self.config.components.items():
            self.context.components[ctype] = {}
            for name, cfg in group.items():
                self.context.components[ctype][name] = self._instantiate(
                    ctype,
                    cfg,
                    label=f"Component '{name}'",
                    expected_type=BaseComponent,
                    name=name,
                )

    def _init_jobs(self) -> None:
        """Instantiate every job declared under config.jobs."""
        for name, cfg in self.config.jobs.items():
            self.context.jobs[name] = self._instantiate(
                ComponentEnum.JOB,
                cfg,
                label=f"Job '{name}'",
                expected_type=BaseJob,
                name=name,
            )

    def _instantiate(
        self,
        ctype: ComponentType,
        cfg: ComponentConfig | JobConfig,
        *,
        label: str,
        expected_type: type[T],
        name: str,
    ) -> T:
        """Resolve cfg.backend through the registry and construct the instance.

        `label` is the human-readable identifier used only in error messages.
        `expected_type` narrows the return type and guards against a backend
        registered under the wrong component type.
        """
        if not cfg.backend:
            raise ValueError(f"{label} is missing the required 'backend' field")
        backend_cls = self.context.registry.get(ctype, cfg.backend)
        if backend_cls is None:
            raise ValueError(f"Unregistered backend '{cfg.backend}' for {label}")

        instance = backend_cls(name=name, app_context=self.context, **cfg.constructor_options())
        if not isinstance(instance, expected_type):
            got, want = type(instance).__name__, expected_type.__name__
            raise TypeError(f"{label} backend '{cfg.backend}' produced {got}, expected {want} subclass")
        return instance

    # ----- Lifecycle -----------------------------------------------------

    async def _start(self) -> None:
        """Start components, then jobs as base > stream > background > cron."""
        async with self._component_mutation_lock:
            logger = get_logger(
                log_to_console=self.config.log_to_console, log_to_file=self.config.log_to_file, force_init=True
            )
            logger.info(f"Starting {self.config.app_name} Application v{__version__}")
            self._acquire_workspace(Path(self.config.workspace_dir), self._workspace_locks, create=True)
            components = topological_order(self.context.components)
            jobs = list(self.context.jobs.values())
            base_jobs = [j for j in jobs if not isinstance(j, (StreamJob, BackgroundJob, CronJob))]
            stream_jobs = [j for j in jobs if isinstance(j, StreamJob)]
            background_jobs = [j for j in jobs if isinstance(j, BackgroundJob)]
            cron_jobs = [j for j in jobs if isinstance(j, CronJob)]
            cron_jobs.sort(key=lambda job: not job.init_steps)
            for c in components + base_jobs + stream_jobs + background_jobs + cron_jobs:
                await self._start_one(c)
            # Let startup runs enter their groups before the first foreground call.
            if any(job.enabled and job.init_steps for job in cron_jobs):
                await asyncio.sleep(0)

    async def _start_one(self, c: BaseComponent) -> None:
        """Start one component and record it for ordered shutdown."""
        if isinstance(c, BaseJob) and not c.enabled:
            self.logger.info(f"Skipping disabled job: {c.name}")
            return
        try:
            if isinstance(c, (BackgroundJob, CronJob)):
                self.logger.info(f"Starting background job: {c.name}")
            await c.start()
            self._started_components.append(c)
        except Exception as e:
            self.logger.exception(f"Failed to start {component_type_name(c.component_type)}:{c.name}: {e}")
            raise

    async def _close(self) -> None:
        """Close in reverse start order so every peer outlives its dependents."""
        try:
            await finish_cleanup(self._close_started_components())
        finally:
            self._workspace_locks.close()

    async def _close_started_components(self) -> None:
        async with self._component_mutation_lock:
            first_error = None
            while self._started_components:
                component = self._started_components.pop()
                try:
                    await component.close()
                except (Exception, asyncio.CancelledError) as exc:
                    self.logger.exception(
                        f"Failed to close {component_type_name(component.component_type)}:{component.name}",
                    )
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                raise first_error

    async def update_component(self, component_enum: ComponentType, name: str, /, **kwargs) -> BaseComponent:
        """Update an existing component by type/name; never creates missing components."""
        async with self._component_mutation_lock:
            component_type = component_type_name(component_enum)
            group = self.context.components.get(component_type)
            if not group or name not in group:
                raise KeyError(f"Component '{name}' not found in {component_type}")

            component = group[name]
            component.update_runtime(kwargs)
            return component

    async def _retire(self, components):
        """Close a superseded or aborted generation in reverse startup order."""
        for component in reversed(components):
            try:
                await component.close()
            except Exception:
                self.logger.exception(f"Failed to close {component.component_type}:{component.name}")

    async def replace_component(
        self,
        component_enum: ComponentType,
        name: str,
        /,
        *,
        config: ComponentConfig | Mapping[str, Any],
        runtime_updates: Mapping[str, Any] | None = None,
    ) -> BaseComponent:
        """Replace an existing component and synchronously commit its references.

        ``config`` is the complete declarative configuration for the new
        component. ``runtime_updates`` injects non-serializable live objects,
        such as an already verified model, before the replacement is started.

        Flush the current component before starting its replacement. Publish
        the bindings, configuration and shutdown order together. A failed
        flush or startup leaves the current component in place. Hosts must
        finish calls that may hold references before replacing a component.
        """
        async with self._component_mutation_lock, AsyncExitStack() as guards:
            component_type = component_type_name(component_enum)
            group = self.context.components.get(component_type)
            config_group = self.config.components.get(component_type)
            if not group or name not in group or config_group is None:
                raise KeyError(f"Component '{name}' not found in {component_type}")

            old_component = group[name]
            replacement_config = (
                config.model_copy(deep=True)
                if isinstance(config, ComponentConfig)
                else ComponentConfig.model_validate(dict(config))
            )
            replacement = self._instantiate(
                component_type,
                replacement_config,
                label=f"Component '{name}'",
                expected_type=BaseComponent,
                name=name,
            )
            replacement.update_runtime(dict(runtime_updates or {}))
            key = component_type, name
            order = topological_order(self.context.components, (key, replacement))
            running = old_component.is_started

            # Prepare in dependency order. Consumers with active resources need
            # new subscriptions and snapshots. Simple bindings can switch in place.
            prepared = {}
            started = []
            current = self.context.components
            try:
                for candidate in order:
                    kind = component_type_name(candidate.component_type)
                    if candidate is not replacement:
                        if not candidate.rebuild_on_dependency_change or not any(
                            (dep.ctype, dep.name) in prepared for dep in candidate.dependencies
                        ):
                            continue
                        candidate = self._instantiate(
                            kind,
                            self.config.components[kind][candidate.name],
                            label=f"Component '{candidate.name}'",
                            expected_type=BaseComponent,
                            name=candidate.name,
                        )
                    candidate.bind_prepared(prepared)
                    if running:
                        await guards.enter_async_context(self.context.component_guard(kind, candidate.name))
                        await current[kind][candidate.name].dump()
                        await candidate.start()
                        started.append(candidate)
                    prepared[kind, candidate.name] = candidate
            except BaseException:
                await finish_cleanup(self._retire(started))
                raise

            # Publish synchronously. Retain Job instances and preserve
            # shutdown ordering even for unhashable user-defined components.
            retired = [c for c in self._started_components if (c.component_type, c.name) in prepared]
            jobs = [c for c in self._started_components if isinstance(c, BaseJob)]
            for (kind, instance_name), new in prepared.items():
                current[kind][instance_name] = new
            config_group[name] = replacement_config
            components = [current[c.component_type][c.name] for c in order]
            for consumer in components + list(self.context.jobs.values()):
                consumer.bind_prepared(prepared)
            if running:
                self._started_components = components + jobs
                await finish_cleanup(self._retire(retired))
            return replacement

    # ----- Job execution -------------------------------------------------

    def get_enabled_job(self, name: str) -> BaseJob:
        """Resolve a job and reject execution when disabled."""
        if name not in self.context.jobs:
            raise KeyError(f"Job '{name}' not found")
        job = self.context.jobs[name]
        job.check_enabled()
        return job

    async def run_job(self, name: str, /, **kwargs) -> Response:
        """Execute a registered job by name and return its final Response."""
        return await self.get_enabled_job(name)(**kwargs)

    async def run_stream_job(self, name: str, /, **kwargs) -> AsyncGenerator[StreamChunk, None]:
        """Execute a streaming job, yielding chunks as they are produced."""
        job = self.get_enabled_job(name)
        if not isinstance(job, StreamJob):
            raise TypeError(f"Job '{name}' is not a stream job")
        async with job.stream(**kwargs) as chunks:
            async for chunk in chunks:
                yield chunk
