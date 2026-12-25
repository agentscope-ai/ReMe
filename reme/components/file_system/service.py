"""Storage-backed file system and execution resources."""

import asyncio
from contextlib import asynccontextmanager, nullcontext

from ...core.component import BaseComponent
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.file_path import PathRestrictions, RemePath, portable_filename_key
from ...schema.file_system_config import FileSystemConfig
from ...schema.file_system_error import FileSystemError
from ...schema.python_execution import PythonRequest
from ...schema.shell import PatchRequest, ShellRequest, ViewImageRequest
from ...utils.concurrency import finish_cleanup
from ..storage import BaseStorage, LocalStorage
from .python.runner import PythonRunner
from .records import writable
from .runtime.context import CallScope, ExecutionContext, intersect_paths
from .runtime.engine import RustEngine
from .runtime.files import ScopedFileOps
from .runtime.operations import Operations, SearchOperation
from .shell.executor import Executor
from .shell.parser import Parser
from .shell.registry import CommandRegistry


@R.register("base")
class FileSystem(BaseComponent):
    """Default file operations, execution engines and active call lifecycle."""

    rebuild_on_dependency_change = True
    config_model = FileSystemConfig
    component_type = ComponentEnum.FILE_SYSTEM

    def __init__(self, *, name=None, backend="base", storage="local", app_context=None, **kwargs):
        super().__init__(name=name, backend=backend, app_context=app_context)
        injected = isinstance(storage, BaseStorage)
        storage_name = storage.name if injected else storage
        config = self.config = self.config_model(storage=storage_name, **kwargs)
        self.storage = (
            storage
            if injected
            else self.bind(
                storage_name,
                BaseStorage,
                default_factory=LocalStorage if storage_name == "local" else None,
                optional=False,
            )
        )
        self.python_config = config.python
        self.limits = config.limits
        self.read_only = config.read_only
        self.default_root = RemePath()
        app_config = app_context.app_config if app_context else None
        self.index_dir = RemePath.from_relative(app_config.index_dir if app_config else "indexes")
        storage_dir = RemePath.from_relative(app_config.storage_dir if app_config else "storage")
        self.derived_dirs = (self.index_dir, storage_dir)
        resource = app_config.workspace_path("resource_dir") if app_config else self.default_root
        self._resource_parts = tuple(map(portable_filename_key, resource.parts))
        self._resource_owner = None

        self.registry = CommandRegistry(config.commands)
        self.engine = RustEngine(config.engine, config.limits.max_pipe_bytes)
        self.operations = Operations(self)
        self.executor = Executor(self, Parser(), self.registry)
        self.search = SearchOperation(self)
        self._active = set()
        self._closing = True
        self._python_runner = None
        self.source_reader = None

    def _overlaps_resources(self, path):
        depth = min(len(path.parts), len(self._resource_parts))
        return tuple(map(portable_filename_key, path.parts[:depth])) == self._resource_parts[:depth]

    def mutation_guard(self, call, *paths):
        """Protect ordinary resource writes, moves in either direction and derived writes."""
        if not self.app_context or self._resource_owner is asyncio.current_task():
            return nullcontext()
        if call.scope.write_guard:
            return call.scope.write_guard(call)
        if any(map(self._overlaps_resources, paths)):
            return self.guard_resources()
        return nullcontext()

    @asynccontextmanager
    async def guard_resources(self):
        """Allow only the owning task to reuse protection for its file mutations."""
        async with self.app_context.job_guard("context.resources"):
            self._resource_owner = asyncio.current_task()
            try:
                yield
            finally:
                self._resource_owner = None

    async def prepare_workspace(self, config) -> None:
        """Initialize the application's writable directories using the configured backend."""
        if self.read_only:
            return
        roots = [config.project_dir, config.resource_dir, config.session_dir, config.global_dir, config.plugin_dir]
        paths = tuple(map(RemePath.from_relative, roots))
        async with self.files(scope=writable(*paths)) as files:
            for path in paths:
                await files.mkdir(path, parents=True)

    async def map_workspace_paths(self, allowed_paths):
        if not isinstance(allowed_paths, PathRestrictions):
            return await self.storage.map_workspace_paths(allowed_paths)
        limits = None
        for source in allowed_paths.sources:
            grants = await self.map_workspace_paths(source)
            limits = grants if limits is None else intersect_paths(limits, grants)
        return limits

    async def view_image(self, request: ViewImageRequest, *, scope: CallScope):
        return await self._run_call("view_image", ViewImageRequest.model_validate(request), scope)

    async def apply_patch(self, request: PatchRequest, *, scope: CallScope):
        return await self._run_call("apply_patch", PatchRequest.model_validate(request), scope)

    async def shell(self, request: ShellRequest, *, scope: CallScope):
        return await self._run_call("shell", ShellRequest.model_validate(request), scope)

    async def python(self, request: PythonRequest, *, scope: CallScope):
        return await self._run_call("python", PythonRequest.model_validate(request), scope)

    @property
    def command_names(self):
        return frozenset(self.registry.commands)

    async def _start(self):
        if not self.storage.is_started:
            raise RuntimeError("storage must be started before FileSystem")
        await self.engine.start(self.registry.native_operations)
        self._python_runner = PythonRunner(self)
        self._closing = False
        if self.app_context and self.name in self.app_context.components.get(self.component_type, {}):
            await self.prepare_workspace(self.app_context.app_config)

    async def _close(self):
        self._closing = True
        await finish_cleanup(self._shutdown(asyncio.current_task()))

    async def _shutdown(self, current):
        try:
            await self._drain(current)
        finally:
            try:
                await self.engine.close()
            except Exception:
                self.logger.exception("Failed to close file engine")
                raise

    async def _drain(self, current):
        calls = tuple(self._active)
        for call in calls:
            if call.task is current:
                await call.close()
            else:
                call.stop()
        await asyncio.gather(*(call.finished.wait() for call in calls if call.task is not current))
        if self._python_runner is not None:
            await self._python_runner.close()
            self._python_runner = None

    def subscribe(self, *, kinds, source_dirs, enqueue):
        """Observe committed changes under directory roots on this storage."""
        from ...schema.storage import FileChange

        roots = tuple(map(RemePath.parse, source_dirs))

        def notify(change):
            if change.kind not in kinds:
                return
            paths = tuple(
                path
                for path in change.paths
                if not any(path.is_within(x) for x in self.derived_dirs)
                and any(path.is_within(root) or change.subtree and root.is_within(path) for root in roots)
            )
            if paths:
                enqueue(FileChange(change.kind, paths, change.subtree))

        subscriptions = self.storage.subscriptions
        subscriptions.add(notify)
        return lambda: subscriptions.discard(notify)

    def _open_call(self, scope, timeout):
        if not isinstance(scope, CallScope):
            raise FileSystemError("invalid_scope", "a trusted CallScope is required")
        if self._closing:
            raise FileSystemError("closed", "file-system component is not started")
        if len(self._active) >= self.limits.max_concurrent_calls:
            raise FileSystemError("busy", "too many active file-system calls")
        if any(call.task is asyncio.current_task() for call in self._active):
            raise FileSystemError("invalid_state", "nested operations must share their parent call")
        if timeout > self.limits.max_timeout:
            raise FileSystemError("invalid_request", "execution_timeout exceeds max_timeout")
        call = ExecutionContext(self, scope, timeout)
        self._active.add(call)
        return call

    async def _close_call(self, call):
        try:
            await finish_cleanup(call.close())
        finally:
            self._active.discard(call)
            call.finished.set()

    async def _run_call(self, kind, request, scope):
        timeout = getattr(request, "execution_timeout", None) or self.limits.default_timeout
        call = self._open_call(scope, timeout)
        result, error = None, None

        try:
            async with asyncio.timeout(timeout) as budget:
                call.check()
                program = await self.executor.prepare(request, call) if kind == "shell" else None
                if kind == "python":
                    self._python_runner.check_code(request.code, call)
                if kind == "python" or any(
                    command.name == "python" and not command.help_requested
                    for command, _ in call.command_plans.values()
                ):
                    await self._python_runner.prepare(call, budget)
                if kind == "shell":
                    result = await self.executor.run(program, call)
                elif kind == "python":
                    code = await self._python_runner.run(request.code, call)
                    result = call.invocation.result(code)
                else:
                    result = await getattr(self.operations, kind)(request, call)
        except asyncio.CancelledError:
            if not call.stopped:
                raise
            error = FileSystemError("cancelled", "file-system call was stopped")
        except TimeoutError:
            error = FileSystemError("timeout", "file-system call timed out")
        except FileSystemError as exc:
            error = exc
        finally:
            try:
                await self._close_call(call)
            except asyncio.CancelledError:
                if not call.stopped:
                    raise
                error = FileSystemError("cancelled", "file-system call was stopped")
        if kind not in ("shell", "python"):
            if error is not None:
                error.details["changed_paths"] = list(call.changed_paths)
                raise error
            return result
        return call.invocation.failure(error) if error is not None else result

    @asynccontextmanager
    async def files(self, *, scope: CallScope, parent=None):
        """Open a bounded binary session, sharing a parent call's budget for internal checks."""
        if parent is not None:
            if parent.fs is not self or scope.write_paths:
                raise FileSystemError("invalid_scope", "nested checks require a read-only view on this file system")
            with parent.invocation_scope(scope):
                parent.check()
                yield ScopedFileOps(parent)
            return
        timeout = self.limits.default_timeout
        call = self._open_call(scope, timeout)
        try:
            async with asyncio.timeout(timeout):
                call.check()
                yield ScopedFileOps(call)
        finally:
            await self._close_call(call)
