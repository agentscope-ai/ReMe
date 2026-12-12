"""Storage-backed file system and execution resources."""

import asyncio
import time
from contextlib import asynccontextmanager

from ...core.registry import R
from ...schema.file_path import RemePath
from ...schema.file_system_error import FileSystemError
from ...schema.python_execution import PythonResult
from ...schema.shell import ShellResult
from ...utils.concurrency import finish_cleanup
from ..storage import LocalStorage
from .base import BaseFileSystem
from .python.runner import PythonRunner
from .runtime.context import CallScope, ExecutionContext
from .runtime.engine import RustEngine
from .runtime.files import ScopedFileOps
from .runtime.operations import Operations, SearchOperation
from .shell.executor import Executor
from .shell.parser import Parser
from .shell.registry import CommandRegistry


@R.register("base")
class FileSystem(BaseFileSystem):
    """Default file operations, execution engines and active call lifecycle."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        config = self.config
        self.registry = CommandRegistry(config.commands)
        self.engine = RustEngine(config.engine)
        self.operations = Operations(self)
        self.executor = Executor(self, Parser(), self.registry)
        self.search = SearchOperation(self)
        self._active = set()
        self._closing = True
        self._python_runner = None

    @property
    def command_names(self):
        return frozenset(self.registry.commands)

    async def _start(self):
        if not self.storage.is_started:
            raise RuntimeError("storage must be started before FileSystem")
        await self.engine.start()
        self._python_runner = PythonRunner(self)
        self._closing = False
        if self.app_context and self.name in self.app_context.components.get(self.component_type, {}):
            await self.prepare_workspace(self.app_context.app_config)

    async def _close(self):
        self._closing = True
        calls = tuple(self._active)
        current = asyncio.current_task()
        for call in calls:
            if call.task is current:
                await call.close()
            else:
                call.stop()
        await asyncio.gather(*(call.finished.wait() for call in calls if call.task is not current))
        if self._python_runner is not None:
            await self._python_runner.close()
        await self.engine.close()

    def subscribe(self, *, kinds, source_dirs, enqueue):
        """Observe committed changes under directory roots on this storage."""
        from ...schema.storage import FileChange

        roots = tuple(map(RemePath.parse, source_dirs))

        def notify(change):
            if change.kind != "reconcile" and change.kind not in kinds:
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
        if isinstance(self.storage, LocalStorage):
            self.storage.watch_external()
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
                    self._python_runner.check_request(request, call)
                if kind == "python" or any(
                    command.name == "python" and not command.help_requested
                    for command, _ in call.command_plans.values()
                ):
                    await self._python_runner.prepare(call, budget)
                if kind == "shell":
                    result = await self.executor.run(program, call)
                elif kind == "python":
                    result = await self._python_runner.run(request, call)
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
        if error is not None:
            cls = ShellResult if kind == "shell" else PythonResult
            stdout = call.stdout.text() if call.stdout is not None else ""
            remaining = self.limits.max_output_bytes - len(stdout.encode())
            stderr_bytes = ((call.stderr.text() if call.stderr is not None else "") + error.message).encode()
            stderr = stderr_bytes[:remaining].decode("utf-8", errors="ignore")
            result = cls(
                exit_code=(124 if error.code == "timeout" else 130 if error.code == "cancelled" else 2),
                stdout=stdout,
                stderr=stderr,
                timed_out=error.code == "timeout",
                error=error.as_dict(),
                truncated=(call.stdout.truncated if call.stdout is not None else False)
                or len(stderr_bytes) > remaining,
            )
        result.changed_paths = list(call.changed_paths)
        result.stages = call.stages
        result.duration_ms = (time.monotonic() - call.started) * 1000
        return result

    @asynccontextmanager
    async def files(self, *, scope: CallScope):
        """Open a bounded binary session sharing this call's grants and deadline."""
        timeout = self.limits.default_timeout
        call = self._open_call(scope, timeout)
        try:
            async with asyncio.timeout(timeout):
                call.check()
                yield ScopedFileOps(call)
        finally:
            await self._close_call(call)
