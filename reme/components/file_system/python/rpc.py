"""WASI host calls dispatched under the parent FileSystem invocation."""

import asyncio
import json
from contextvars import ContextVar

from pydantic import ValidationError
from pydantic_core import to_json

from ....schema.file_system import FileSystemError
from ....schema.python_execution import FILE_TOOL_REQUESTS

inside_python = ContextVar("reme_inside_python", default=False)


class RemeBridge:
    def __init__(self, call, scope):
        self.call, self.fs, self.scope = call, call.fs, scope
        upper = frozenset(self.fs.python_config.exposed_ops)
        self.allowed = upper if scope.ops is None else upper & scope.ops

    async def respond(self, data):
        """Validate even raw guest calls before dispatching them under this invocation's grants."""
        self.call.consume("rpc_calls", maximum=self.fs.python_config.max_rpc_calls)
        try:
            message = json.loads(data)
            if not (
                isinstance(message, list)
                and len(message) == 2
                and isinstance(message[0], str)
                and isinstance(message[1], dict)
            ):
                raise ValueError("invalid request")
            with self.call.rpc_scope(self.scope):
                result = await self.invoke(*message)
            response = {"result": result}
        except FileSystemError as exc:
            if exc.code in ("limit_exceeded", "timeout", "cancelled"):
                raise
            response = {"error": exc.as_dict()}
        except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
            response = {
                "error": {
                    "code": "invalid_request",
                    "message": "Invalid file operation arguments",
                }
            }
        return to_json(response)

    async def invoke(self, method, payload):
        call = self.call
        call.check()
        if method not in self.allowed:
            raise FileSystemError("permission_denied", "operation is not exposed to this Python call")
        if method not in FILE_TOOL_REQUESTS:
            return await self.file_method(method, payload)
        request = FILE_TOOL_REQUESTS[method].model_validate(payload)
        if method == "view_image":
            preview = await self.fs.operations.view_image(request, call)
            call.consume(
                "python_output",
                len(preview.image_url),
                maximum=call.limits.max_output_bytes,
            )
            call.images.append(preview)
            return preview.model_dump(mode="json")
        return (await getattr(self.fs.operations, method)(request, call)).model_dump(mode="json")

    async def file_method(self, method, payload):
        import base64
        from fnmatch import fnmatchcase

        from ....schema.storage import WriteCondition
        from ..runtime.engine import OutputCollector, bytes_source
        from ..runtime.files import ScopedFileOps

        files = ScopedFileOps(self.call)
        if method == "command":
            name, argv = payload["name"], payload["argv"]
            if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
                raise FileSystemError("invalid_arguments", "argv requires a list of strings")
            self.fs.registry.require(name, self.call.scope)
            if name == "python":
                raise FileSystemError("permission_denied", "Nested Python is unavailable")
            stdin = base64.b64decode(payload.get("stdin", ""), validate=True)
            output = OutputCollector(self.call.limits.max_output_bytes)
            guard = inside_python.set(True)
            try:
                status = await self.fs.executor.run_argv([name, *argv], self.call, bytes_source(stdin), output.write)
            finally:
                inside_python.reset(guard)
            return {
                "exit_code": status,
                "stdout": base64.b64encode(output.data).decode(),
                "stderr": "",
                "truncated": output.truncated,
                "changed_paths": [str(path) for path in self.call.changed_paths],
            }
        path = payload.get("path", "remefs://")
        command = {"ls": "ls", "stat": "stat", "find": "find", "grep": "rg"}.get(method)
        if command:
            self.fs.registry.require(command, self.call.scope)
        if method == "ls":
            return [info.as_dict() async for info in files.iterdir(path, hidden=payload.get("hidden", False))]
        if method == "stat":
            return (await files.stat(path, navigation=True)).as_dict()
        if method == "find":
            return [
                info.as_dict()
                async for info in files.walk(
                    path,
                    hidden=payload.get("hidden", False),
                    maxdepth=payload.get("max_depth"),
                )
                if fnmatchcase(info.path.name, payload.get("name", "*")) and payload.get("kind") in (None, info.kind)
            ]
        if method == "grep":
            from contextlib import aclosing

            from ..shell.compute import search_plan

            limit = payload.get("limit", 100)
            if type(limit) is not int or limit < 1 or limit > self.call.limits.max_entries:
                raise FileSystemError("invalid_arguments", "Invalid grep limit")
            args = [
                *(["-F"] if payload.get("literal") else []),
                *(["-i"] if payload.get("ignore_case") else []),
                "-e",
                payload["pattern"],
                "--",
                path,
            ]
            plan = search_plan(self.fs.registry.parse("rg", args, self.call.scope))
            config, paths = plan.configuration, plan.paths
            run = self.fs.search.run(
                config,
                paths,
                self.call,
                globs=[payload["glob"]] if payload.get("glob") else (),
            )
            matches = []
            async with aclosing(self.fs.search.events(run)) as events:
                async for event in events:
                    if hasattr(event, "line_number"):
                        if len(matches) == limit:
                            return {"matches": matches, "truncated": True}
                        matches.append(
                            {
                                "path": event.path,
                                "line": event.line_number,
                                "text": event.text,
                            }
                        )
            return {"matches": matches, "truncated": False}
        if method == "read_bytes":
            return base64.b64encode(await files.collect(path)).decode()
        if method == "write_bytes":
            data = base64.b64decode(payload["data"], validate=True)
            version, mode = payload.get("expected_version"), payload.get("mode", "create")
            if mode not in {"create", "replace", "append"} or mode == "create" and version is not None:
                raise FileSystemError("invalid_arguments", "Invalid write mode or version")
            target = files.resolve(path, write=True)[0]
            async with self.fs.storage.update_locks.setdefault(target, asyncio.Lock()):
                if mode == "append":
                    old = await files.exists(target)
                    if old is not None:
                        prior = await files.read_blob(target)
                        if version is not None and version != prior.version:
                            raise FileSystemError("file_conflict", "File changed")
                        version, data = prior.version, prior.data + data
                    elif version is None:
                        mode = "create"
                condition = (
                    WriteCondition("missing")
                    if mode == "create"
                    else (WriteCondition("version", version) if version is not None else WriteCondition())
                )
                return (await files.write_bytes(target, data, condition=condition)).as_dict()
        raise FileSystemError("permission_denied", f"Unknown file method: {method}")
