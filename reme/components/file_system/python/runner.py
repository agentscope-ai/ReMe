"""Execute each Python request in a fresh WASI guest and serve its authorized file calls."""

import asyncio
import json
import os
import sys
import time
from contextlib import suppress
from pathlib import Path

from ....schema.file_system import FileSystemError
from ....schema.shell import ShellResult
from ....utils.concurrency import finish_cleanup
from ..runtime.engine import OutputCollector, captured_output
from .rpc import RemeBridge
from .worker import HEADER, Message, packet


class PythonRunner:
    def __init__(self, fs):
        self.fs = fs
        self._active = 0
        self._idle = []
        self._prepared = False
        self._startup_lock = asyncio.Lock()

    async def prepare(self, call, budget):
        """Prepare once, before any user code or pipeline stage starts."""
        if self._prepared:
            return
        call.check()
        remaining = call.deadline - time.monotonic()
        budget.reschedule(None)
        try:
            async with asyncio.timeout(180), self._startup_lock:
                if not self._prepared:
                    await self._warm()
                    self._prepared = True
        except TimeoutError as exc:
            raise FileSystemError("sandbox_error", "WASI initialization timed out") from exc
        finally:
            call.deadline = time.monotonic() + remaining
            budget.reschedule(asyncio.get_running_loop().time() + remaining)

    async def _warm(self):
        process = await self._spawn()
        try:
            process.stdin.write(packet(Message.PREPARE, b""))
            await process.stdin.drain()
            kind, size = HEADER.unpack(await process.stdout.readexactly(HEADER.size))
            if kind == Message.ERROR and size <= 1024:
                raise FileSystemError("sandbox_error", (await process.stdout.readexactly(size)).decode())
            if kind != Message.PREPARE or size:
                raise FileSystemError("sandbox_error", "Cannot prepare the WASI interpreter")
        except BaseException as exc:
            await finish_cleanup(self._dispose(process))
            if isinstance(exc, (OSError, asyncio.IncompleteReadError)):
                raise FileSystemError("sandbox_error", "WASI initialization did not finish") from exc
            raise
        self._idle.append(process)

    async def close(self):
        await asyncio.gather(*(self._dispose(process) for process in self._idle))
        self._idle.clear()

    def check_request(self, request, call):
        if not call.scope.python_enabled:
            raise FileSystemError("permission_denied", "Python orchestration is disabled")
        if len(request.code.encode()) > self.fs.python_config.max_code_bytes:
            raise FileSystemError("limit_exceeded", "max_code_bytes exceeded")

    async def run(self, request, call, *, stdin=None, emit=None):
        self.check_request(request, call)
        if self._active >= call.limits.max_concurrent_calls:
            raise FileSystemError("busy", "too many active Python sandboxes")
        self._active += 1
        try:
            return await self._execute(request.code, call, stdin, emit)
        finally:
            self._active -= 1

    async def _execute(self, code, call, stdin, emit):
        display_limit = call.limits.display_bytes
        output_limit = call.limits.max_pipe_bytes
        standalone = emit is None
        scope = call.scope
        input_data = bytearray()
        if standalone:
            call.stdout = OutputCollector(display_limit)
            call.stderr = OutputCollector(display_limit, keep_tail=True)
            emit = call.stdout
        if stdin is not None:
            if scope.nested_python is not None:
                scope = scope.intersect(scope.nested_python)
            async for chunk in stdin:
                if len(input_data) + len(chunk) > call.limits.max_pipe_bytes:
                    raise FileSystemError("limit_exceeded", "Python stdin exceeds max_pipe_bytes")
                input_data.extend(chunk)
        bridge = RemeBridge(call, scope)
        # JSON escaping can use six bytes per source byte, plus the method's envelope.
        message_bytes = 6 * max(call.limits.max_file_bytes, output_limit, display_limit) + 65536
        config = dict(
            code=code,
            message_bytes=message_bytes,
            memory_bytes=self.fs.python_config.max_memory_bytes,
            output_bytes=output_limit,
        )
        process = self._idle.pop() if self._idle else await self._spawn()
        reusable = False
        try:
            process.stdin.write(packet(Message.START, json.dumps(config).encode()))
            process.stdin.write(packet(Message.STDIN, input_data))
            await process.stdin.drain()
            while True:
                kind, size = HEADER.unpack(await process.stdout.readexactly(HEADER.size))
                if size > message_bytes:
                    raise FileSystemError("limit_exceeded", "Python sandbox message exceeds limit")
                data = await process.stdout.readexactly(size)
                if kind in (Message.STDOUT, Message.STDERR):
                    call.consume("python_output", size, maximum=output_limit)
                    await (emit if kind == Message.STDOUT else call.write_stderr)(data)
                elif kind == Message.REQUEST:
                    response = await bridge.respond(data)
                    if len(response) > message_bytes:
                        raise FileSystemError("limit_exceeded", "Python file response exceeds limit")
                    process.stdin.write(packet(Message.RESPONSE, response))
                    await process.stdin.drain()
                elif kind == Message.EXIT:
                    reusable = True
                    output = captured_output(call.stdout, call.stderr, display_limit) if standalone else {}
                    return ShellResult(
                        exit_code=int(data),
                        **output,
                        images=call.images,
                    )
                elif kind == Message.LIMIT:
                    raise FileSystemError("limit_exceeded", data.decode())
                else:
                    message = data.decode() if kind == Message.ERROR else "Invalid Python sandbox message"
                    raise FileSystemError("sandbox_error", message)
        except (
            asyncio.IncompleteReadError,
            BrokenPipeError,
            ConnectionResetError,
        ) as exc:
            raise FileSystemError("sandbox_error", "Python sandbox stopped unexpectedly") from exc
        finally:
            try:
                if bridge.iterators.active:
                    await finish_cleanup(bridge.iterators.aclose())
            finally:
                if reusable:
                    self._idle.append(process)
                else:
                    await finish_cleanup(self._dispose(process))

    @staticmethod
    async def _spawn():
        worker = Path(__file__).with_name("worker.py")
        environment = {
            k: os.environ[k]
            for k in (
                "HOME",
                "USERPROFILE",
                "HOMEDRIVE",
                "HOMEPATH",
                "LOCALAPPDATA",
                "SYSTEMROOT",
                "WINDIR",
                # Wasmtime selects its Windows DLL via platform.machine() on Python 3.11.
                "PROCESSOR_ARCHITECTURE",
                "PROCESSOR_ARCHITEW6432",
                "PATH",
                "TMPDIR",
                "TEMP",
                "TMP",
            )
            if k in os.environ
        }
        try:
            return await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                "-B",
                "-u",
                str(worker),
                env=environment,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise FileSystemError("sandbox_error", "Cannot start the Python sandbox worker") from exc

    @staticmethod
    async def _dispose(process):
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        await process.communicate()
