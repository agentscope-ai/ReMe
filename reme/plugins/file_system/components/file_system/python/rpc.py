"""Dispatch one literal command from the WASI guest under the parent's grants."""

import json
from dataclasses import replace

from pydantic import ConfigDict, Field, ValidationError

from reme.core.schema.file_system_error import FileSystemError
from reme.core.schema.validation import StrictModel

from ..shell.registry import PYTHON_COMMANDS


class CommandRequest(StrictModel):
    model_config = ConfigDict(val_json_bytes="base64")
    argv: list[str] = Field(min_length=1)
    stdin: bytes | None = None


class RemeBridge:
    def __init__(self, call):
        self.call = call
        scope = call.scope
        if scope.nested_python is not None:
            scope = scope.intersect(scope.nested_python)
        commands = scope.allowed_commands(call.fs.command_names & PYTHON_COMMANDS)
        self.scope = replace(scope, commands=commands, python_enabled=False, nested_python=None, capture_output=True)

    async def respond(self, data):
        call = self.call
        call.consume("rpc_calls", maximum=call.fs.python_config.max_rpc_calls)
        with call.invocation_scope(self.scope) as invocation:
            try:
                request = CommandRequest.model_validate_json(data)
            except ValidationError:
                result = invocation.failure(FileSystemError("invalid_request", "Invalid Python command request"))
            else:
                if request.stdin is not None:
                    call.consume("max_pipe_bytes", len(request.stdin))
                try:
                    result = await call.fs.executor.run_command(request.argv, request.stdin, call)
                except FileSystemError as exc:
                    if exc.code in ("limit_exceeded", "timeout", "cancelled"):
                        raise
                    result = invocation.failure(exc)
            # Keep the streams out of JSON. Escaping control bytes can expand them sixfold.
            stderr = result.stderr.encode()
            error = result.error and result.error["code"]
            header = {"exit_code": result.exit_code, "error": error, "stderr_bytes": len(stderr)}
            return b"".join((json.dumps(header).encode(), b"\n", stderr, result.stdout.encode()))
