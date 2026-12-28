"""Execute each Python request in a fresh WASI guest and serve its authorized file calls."""

import asyncio
import json
import os
import sys
import time
from contextlib import suppress
from pathlib import Path

from reme.app.utils.concurrency import finish_cleanup
from reme.core.schema.file_system_error import FileSystemError

from .rpc import RemeBridge
from .worker import HEADER, Message, packet


class PythonRunner:
    def __init__(self, fs, *, host=False):
        self.host = host
        self.fs = fs
        self._active = 0
        self._idle = []
        self._prepared = host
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

    def check_code(self, code, call):
        call.scope.require_python()
        if "\0" in code:
            raise FileSystemError("invalid_arguments", "Python source cannot contain NUL")
        if len(code.encode()) > self.fs.python_config.max_code_bytes:
            raise FileSystemError("limit_exceeded", "max_code_bytes exceeded")

    async def run(self, code, call, *, stdin=None, emit=None):
        if self._active >= call.limits.max_concurrent_calls:
            raise FileSystemError("busy", "too many active Python sandboxes")
        self._active += 1
        try:
            return await self._execute(code, call, stdin, emit)
        finally:
            self._active -= 1

    async def _execute(self, code, call, stdin, emit):
        output_limit = call.limits.max_pipe_bytes
        input_data = bytearray()
        if emit is None:
            emit = call.invocation.output
        if stdin is not None:
            async for chunk in stdin:
                if len(input_data) + len(chunk) > call.limits.max_pipe_bytes:
                    raise FileSystemError("limit_exceeded", "Python stdin exceeds max_pipe_bytes")
                input_data.extend(chunk)
        bridge = RemeBridge(call)
        # The largest request has JSON-escaped argv and base64 stdin. Replies carry raw UTF-8.
        message_bytes = 6 * call.limits.max_cmd_bytes + 4 * ((output_limit + 2) // 3) + 65536
        config = dict(
            code=code,
            commands=sorted(bridge.scope.commands),
            merge_stderr=call.stderr_is(emit),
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
                    reusable = not self.host
                    return int(data)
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
            if reusable:
                self._idle.append(process)
            else:
                await finish_cleanup(self._dispose(process))

    async def _spawn(self):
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
                *(["--host"] if self.host else []),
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
