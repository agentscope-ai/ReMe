"""Storage-backed file system and execution resources."""

import asyncio
from contextlib import asynccontextmanager, nullcontext

from reme.app import Ref, register
from reme.app.utils.concurrency import finish_cleanup
from reme.core.component import BaseComponent
from reme.core.schema.file_path import BackendPath, PathGrant, PathRestrictions, RemePath, portable_filename_key
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.schema.file_system_config import FileSystemConfig
from reme.plugins.file_system.schema.python_execution import PythonRequest
from reme.plugins.file_system.schema.shell import (
    PatchRequest,
    ShellRequest,
    ViewImageRequest,
)

from ...runtime.context import CallScope, ExecutionContext, intersect_paths
from ...runtime.files import ScopedFileOps
from ...runtime.records import writable
from ..storage import BaseStorage, LocalStorage
from .engine import RustEngine
from .operations import Operations, SearchOperation
from .python.runner import PythonRunner
from .shell.executor import Executor
from .shell.parser import Parser
from .shell.registry import CommandRegistry


@register("base")
class FileSystem(BaseComponent):
    """Default file operations, execution engines and active call lifecycle."""

    settings_model = FileSystemConfig
    storage = Ref(BaseStorage, default_factory=LocalStorage)
    component_type = "file_system"

    def __init__(self, *, backend="base", **kwargs):
        super().__init__(backend=backend, **kwargs)
        config = self.config = self.settings
        self.python_config = config.python
        self.limits = config.limits
        self.read_only = config.read_only
        self.default_root = RemePath()
        self._resource_owner = None

        self.registry = CommandRegistry(config.commands)
        self.engine = RustEngine(config.engine, config.limits.max_pipe_bytes)
        self.operations = Operations(self)
        self.executor = Executor(self, Parser(), self.registry)
        self.search = SearchOperation(self)
        self._active = {}
        self._closing = True
        self._python_runner = None
        self.source_epoch = 0

    def _overlaps_resources(self, path):
        depth = min(len(path.parts), len(self._resource_parts))
        return tuple(map(portable_filename_key, path.parts[:depth])) == self._resource_parts[:depth]

    def mutation_guard(self, call, *paths):
        """Protect ordinary resource writes, moves in either direction and derived writes."""
        if self._resource_owner is asyncio.current_task():
            return nullcontext()
        if call.scope.write_guard:
            return call.scope.write_guard(call)
        if any(map(self._overlaps_resources, paths)):
            return self.guard_resources()
        return nullcontext()

    @asynccontextmanager
    async def guard_resources(self):
        """Allow only the owning task to reuse protection for its file mutations."""
        async with self.storage.resource_lock:
            self._resource_owner = asyncio.current_task()
            try:
                yield
            finally:
                self._resource_owner = None

    async def prepare_workspace(self) -> None:
        """Initialize the application's writable directories using the configured backend."""
        if self.read_only:
            return
        paths = self.workspace_dirs.file_roots
        async with self.files(scope=writable(*paths)) as files:
            for path in paths:
                await files.mkdir(path, parents=True)

    async def resolve_allowed_paths(self, allowed_paths):
        """Intersect ReMeFS grants and keep existing files scoped to the file itself."""
        if allowed_paths is None:
            return None
        if isinstance(allowed_paths, PathRestrictions):
            limits = None
            for source in allowed_paths.sources:
                grants = await self.resolve_allowed_paths(source)
                limits = grants if limits is None else intersect_paths(limits, grants)
            return limits

        if not isinstance(allowed_paths, (list, tuple)):
            return ()
        result = []
        for raw in allowed_paths:
            path = RemePath.parse(raw)
            try:
                info = await self.storage.stat(BackendPath(path.parts))
            except FileSystemError as exc:
                if exc.code != "not_found":
                    return ()
                recursive = True
            else:
                recursive = info.kind == "directory"
            result.append(PathGrant(path, recursive))
        return tuple(result)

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

    @property
    def index_dir(self):
        return RemePath.from_relative(self.workspace_dirs.index_dir)

    @property
    def derived_dirs(self):
        return self.index_dir, RemePath.from_relative(self.workspace_dirs.storage_dir)

    async def _start(self):
        resource = self.workspace_dirs.workspace_path("resource_dir")
        self._resource_parts = tuple(map(portable_filename_key, resource.parts))
        if not self.storage.is_started:
            raise RuntimeError("storage must be started before FileSystem")
        await self.engine.start(self.registry.native_operations)
        self._python_runner = PythonRunner(self, host=bool(self.app and getattr(self.app, "host_python", False)))
        self._closing = False
        if self.app and self.app.graph.items.get((self.component_type, self.name)) is self:
            await self.prepare_workspace()

    async def _close(self):
        self._closing = True
        owned = self._active.get(asyncio.current_task())
        others = [call for call in self._active.values() if call is not owned]
        for call in others:
            if not call.closed:
                call.stop()
        try:
            if owned is not None:
                await self._close_call(owned)
        finally:
            await finish_cleanup(self._shutdown(others))

    async def _shutdown(self, others):
        try:
            await asyncio.gather(*(call.finished.wait() for call in others))
            if self._python_runner is not None:
                await self._python_runner.close()
                self._python_runner = None
        finally:
            try:
                await self.engine.close()
            except Exception:
                self.logger.exception("Failed to close file engine")
                raise

    def subscribe(self, *, kinds, source_dirs, enqueue):
        """Observe committed changes under directory roots on this storage."""
        from reme.plugins.file_system.schema.storage import FileChange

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
        if asyncio.current_task() in self._active:
            raise FileSystemError("invalid_state", "nested operations must share their parent call")
        if timeout > self.limits.max_timeout:
            raise FileSystemError("invalid_request", "execution_timeout exceeds max_timeout")
        call = ExecutionContext(self, scope, timeout)
        self._active[call.task] = call
        return call

    async def _close_call(self, call):
        # A component shutdown inside files() may have already ended this session.
        if call.closed:
            return
        try:
            await call.close()
        finally:
            del self._active[call.task]
            call.finished.set()

    async def _run_call(self, kind, request, scope):
        timeout = getattr(request, "execution_timeout", None) or self.limits.default_timeout
        call = self._open_call(scope, timeout)
        result, error = None, None

        try:
            async with asyncio.timeout(timeout) as budget, self.storage.verification_budget(call.charge_read):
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
            async with asyncio.timeout(timeout), self.storage.verification_budget(call.charge_read):
                call.check()
                yield ScopedFileOps(call)
        finally:
            await self._close_call(call)
