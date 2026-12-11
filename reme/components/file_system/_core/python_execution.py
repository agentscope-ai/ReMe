"""One isolated interpreter per call; authenticated IPC reuses the parent scope."""

import asyncio
import json
import os
import secrets
import signal
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

from pydantic import ValidationError

from ....schema.file_system import FileSystemError
from ....schema.python_execution import PythonResult
from ....utils.async_utils import finish_cleanup
from .isolation import isolated_command
from .python_bridge import MODELS, RemeBridge
from .python_rpc import PipeChannel
from .streams import OutputCollector


class PythonRunner:
    def __init__(self, fs):
        self.fs = fs
        if not set(fs.python_config.exposed_ops) <= MODELS.keys():
            raise ValueError("unknown python.exposed_ops")

    async def run(self, request, call):
        config = self.fs.python_config
        if not config.enabled:
            raise FileSystemError("permission_denied", "Python orchestration is disabled")
        if len(request.code.encode()) > config.max_code_bytes:
            raise FileSystemError("limit_exceeded", "max_code_bytes exceeded")
        if os.name != "posix":
            raise FileSystemError("unsupported_platform", "isolated Python execution is unavailable")
        stdout, stderr = OutputCollector(call.limits.max_output_bytes), OutputCollector(call.limits.max_output_bytes)
        call.stdout, call.stderr = stdout, stderr
        bridge = RemeBridge(call)
        descriptors = []
        process, channel = None, None
        workers = []
        try:
            with tempfile.TemporaryDirectory(prefix="reme-python-", dir=os.path.realpath(tempfile.gettempdir())) as cwd:
                child_read, parent_write = os.pipe()
                parent_read, child_write = os.pipe()
                descriptors.extend((child_read, parent_write, parent_read, child_write))
                bootstrap = dict(
                    token=secrets.token_urlsafe(32),
                    session=secrets.token_urlsafe(24),
                    code=request.code,
                    frame_bytes=config.max_rpc_control_bytes,
                    chunk_bytes=config.max_rpc_chunk_bytes,
                    message_bytes=call.limits.max_file_bytes * 6 + config.max_rpc_control_bytes,
                )
                command, environment = isolated_command(
                    config.executable or sys.executable,
                    Path(__file__).with_name("python_sdk.py"),
                    cwd,
                    (child_read, child_write),
                )
                process = await asyncio.create_subprocess_exec(
                    *command,
                    cwd=cwd,
                    env=environment,
                    pass_fds=(child_read, child_write),
                    start_new_session=True,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                os.close(child_read)
                os.close(child_write)
                descriptors.remove(child_read)
                descriptors.remove(child_write)
                channel = PipeChannel(
                    parent_read,
                    parent_write,
                    config.max_rpc_control_bytes,
                    config.max_rpc_chunk_bytes,
                    bootstrap["message_bytes"],
                )
                descriptors.clear()
                process.stdin.write(json.dumps(bootstrap, ensure_ascii=False).encode() + b"\n")
                await process.stdin.drain()
                process.stdin.close()

                async def capture(stream, collector):
                    while chunk := await stream.read(65536):
                        call.consume("python_output", len(chunk), maximum=call.limits.max_output_bytes)
                        await collector.write(chunk)

                async def serve():
                    expected = 1
                    try:
                        while True:
                            envelope = await channel.receive()
                            if set(envelope) != {"token", "session", "sequence", "method", "payload"} or not (
                                secrets.compare_digest(str(envelope["token"]), bootstrap["token"])
                                and envelope["session"] == bootstrap["session"]
                                and envelope["sequence"] == expected
                                and type(envelope["sequence"]) is int
                                and isinstance(envelope["method"], str)
                            ):
                                raise FileSystemError("invalid_rpc", "invalid RPC authentication or sequence")
                            try:
                                result = await bridge.invoke(envelope["method"], envelope["payload"])
                                response = dict(sequence=expected, result=result)
                            except ValidationError:
                                response = dict(
                                    sequence=expected,
                                    error=dict(code="invalid_request", message="invalid RPC arguments"),
                                )
                            except FileSystemError as exc:
                                if exc.code in ("limit_exceeded", "timeout", "cancelled"):
                                    raise
                                response = dict(sequence=expected, error=exc.as_dict())
                            await channel.send(response)
                            expected += 1
                    except EOFError:
                        return

                workers = [
                    asyncio.create_task(capture(process.stdout, stdout)),
                    asyncio.create_task(capture(process.stderr, stderr)),
                    asyncio.create_task(serve()),
                ]
                wait = asyncio.create_task(process.wait())
                workers.append(wait)
                while not wait.done():
                    done, _ = await asyncio.wait([wait, *workers[:-1]], return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        if task is not wait:
                            task.result()
                            workers.remove(task)
                    if not any(task is not wait for task in workers) and not wait.done():
                        await wait
                await asyncio.gather(*(task for task in workers if task is not wait))
                result = PythonResult(exit_code=wait.result(), stdout=stdout.text(), stderr=stderr.text())
                result.truncated = stdout.truncated or stderr.truncated
                return result
        finally:

            async def cleanup():
                if process is not None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    await process.wait()
                for task in workers:
                    if not task.done():
                        task.cancel()
                if workers:
                    await asyncio.gather(*workers, return_exceptions=True)
                if channel is not None:
                    channel.close()
                for descriptor in descriptors:
                    with suppress(OSError):
                        os.close(descriptor)

            await finish_cleanup(cleanup())
