"""Application-owned file capability. Backends implement primitives, Steps adapt requests."""

import asyncio
import time
from abc import abstractmethod
from contextlib import suppress

from ..base import BaseComponent
from ...enumeration import ComponentEnum
from ...schema.file_system import FileSystemError
from ...schema.python_execution import PythonConfig, PythonRequest, PythonResult
from ...schema.shell import (
    EditRequest,
    EngineConfig,
    ReadRequest,
    ShellLimits,
    ShellRequest,
    ShellResult,
    ShellSyntax,
    WriteRequest,
    ViewImageRequest,
)
from ...utils.async_utils import finish_cleanup
from ._core.context import CallScope, ExecutionContext
from ._core.engine import RustEngine
from ._core.executor import Executor
from ._core.operations import Operations
from ._core.parser import Parser
from ._core.registry import CommandRegistry


class BaseFileSystem(BaseComponent):
    component_type = ComponentEnum.FILE_SYSTEM

    def __init__(
        self,
        *,
        commands=None,
        engine=None,
        shell=None,
        python=None,
        limits=None,
        max_concurrent_operations=16,
        **kwargs,
    ):
        unknown = set(kwargs) - {"name", "backend", "app_context"}
        if unknown:
            raise ValueError(f"unknown file-system configuration: {', '.join(sorted(unknown))}")
        super().__init__(**kwargs)
        self.engine_config = EngineConfig.model_validate({} if engine is None else engine)
        self.shell_config = ShellSyntax.model_validate({} if shell is None else shell)
        self.python_config = PythonConfig.model_validate({} if python is None else python)
        self.limits = ShellLimits.model_validate({} if limits is None else limits)
        if (
            isinstance(max_concurrent_operations, bool)
            or not isinstance(max_concurrent_operations, int)
            or max_concurrent_operations < 1
        ):
            raise ValueError("max_concurrent_operations must be a positive integer")
        self.max_concurrent_operations = max_concurrent_operations
        self.registry = CommandRegistry(commands)
        self.engine = RustEngine(self.engine_config)
        self.operations = Operations(self)
        self.executor = Executor(self, Parser(), self.registry)
        from ._core.search import SearchOperation

        self.search = SearchOperation(self)
        self._active = set()
        self._closing = True
        self._python_runner = None

    async def _start(self):
        await self.engine.start()
        await self._open_backend()
        from ._core.python_execution import PythonRunner

        self._python_runner = PythonRunner(self)
        self._closing = False

    async def _close(self):
        self._closing = True
        calls = tuple(self._active)
        for call in calls:
            call.stop()
        if calls:
            await asyncio.gather(*(call.task for call in calls), return_exceptions=True)
        await self.engine.close()
        await self._close_backend()

    async def view_image(self, request: ViewImageRequest, *, scope: CallScope):
        return await self._run_call("view_image", ViewImageRequest.model_validate(request), scope)

    async def read(self, request: ReadRequest, *, scope: CallScope):
        return await self._run_call("read", ReadRequest.model_validate(request), scope)

    async def write(self, request: WriteRequest, *, scope: CallScope):
        return await self._run_call("write", WriteRequest.model_validate(request), scope)

    async def edit(self, request: EditRequest, *, scope: CallScope):
        return await self._run_call("edit", EditRequest.model_validate(request), scope)

    async def shell(self, request: ShellRequest, *, scope: CallScope):
        return await self._run_call("shell", ShellRequest.model_validate(request), scope)

    async def python(self, request: PythonRequest, *, scope: CallScope):
        return await self._run_call("python", PythonRequest.model_validate(request), scope)

    async def _run_call(self, kind, request, scope):
        if not isinstance(scope, CallScope):
            raise FileSystemError("invalid_scope", "a trusted CallScope is required")
        if self._closing or not self.is_started:
            raise FileSystemError("closed", "file-system component is not started")
        if len(self._active) >= self.limits.max_concurrent_calls:
            raise FileSystemError("busy", "too many active file-system calls")
        if any(call.task is asyncio.current_task() for call in self._active):
            raise FileSystemError("invalid_state", "nested operations must share their parent call")
        timeout = getattr(request, "execution_timeout", None) or self.limits.default_timeout
        if timeout > self.limits.max_timeout:
            raise FileSystemError("invalid_request", "execution_timeout exceeds max_timeout")
        call = ExecutionContext(self, scope, timeout)
        self._active.add(call)
        watcher = None
        output, result, error = None, None, None

        async def watch_stop():
            await scope.stop_event.wait()
            call.stop()

        try:
            if scope.stop_event is not None:
                watcher = asyncio.create_task(watch_stop())
            async with asyncio.timeout(timeout):
                call.check()
                if kind == "shell":
                    status, output = await self.executor.run(request, call)
                    result = ShellResult(exit_code=status, stdout=output.text(), truncated=output.truncated)
                elif kind == "python":
                    result = await self._python_runner.run(request, call)
                else:
                    return await getattr(self.operations, kind)(request, call)
        except asyncio.CancelledError:
            if not call.stopped:
                raise
            error = FileSystemError("cancelled", "file-system call was stopped")
        except TimeoutError:
            error = FileSystemError("timeout", "file-system call timed out")
        except FileSystemError as exc:
            error = exc
        finally:

            async def cleanup():
                try:
                    if watcher is not None:
                        watcher.cancel()
                        with suppress(asyncio.CancelledError):
                            await watcher
                    closed = await asyncio.gather(
                        *(cursor.aclose() for cursor in call.cursors.values()), return_exceptions=True
                    )
                    for failure in closed:
                        if isinstance(failure, BaseException):
                            raise failure
                finally:
                    self._active.discard(call)

            try:
                await finish_cleanup(cleanup())
            except asyncio.CancelledError:
                if not call.stopped:
                    raise
                error = FileSystemError("cancelled", "file-system call was stopped")
                if kind not in ("shell", "python"):
                    raise error
        if kind not in ("shell", "python"):
            error.details["changed_paths"] = list(call.changed_paths)
            raise error
        if error is not None:
            cls = ShellResult if kind == "shell" else PythonResult
            stdout = call.stdout.text() if call.stdout is not None else ""
            remaining = self.limits.max_output_bytes - len(stdout.encode())
            stderr_bytes = ((call.stderr.text() if call.stderr is not None else "") + error.message).encode()
            stderr = stderr_bytes[:remaining].decode("utf-8", errors="ignore")
            result = cls(
                exit_code=124 if error.code == "timeout" else 130 if error.code == "cancelled" else 2,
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

    async def _open_backend(self):
        pass

    async def _close_backend(self):
        pass

    @property
    @abstractmethod
    def capabilities(self):
        raise NotImplementedError

    @abstractmethod
    async def _stat(self, path):
        raise NotImplementedError

    @abstractmethod
    def _iterdir(self, path):
        raise NotImplementedError

    @abstractmethod
    def _read_bytes(self, path):
        raise NotImplementedError

    @abstractmethod
    async def _write_bytes(self, path, data, *, condition):
        raise NotImplementedError

    @abstractmethod
    async def _mkdir(self, path, *, parents=False):
        raise NotImplementedError

    @abstractmethod
    async def _rename(self, src, dst, *, overwrite=False, require_atomic=True):
        raise NotImplementedError

    @abstractmethod
    async def _unlink(self, path, *, expected_version=None):
        raise NotImplementedError

    @abstractmethod
    async def _rmdir(self, path):
        raise NotImplementedError

    async def _set_times(self, path, **kwargs):
        raise FileSystemError("unsupported_operation", "backend does not support timestamp updates")
