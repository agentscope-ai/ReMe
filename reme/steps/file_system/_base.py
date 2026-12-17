"""Shared request validation and response handling for FileSystem Steps."""

from dataclasses import replace

from ...components.context_agent.control import current_run
from ...components.file_system import BaseFileSystem, CallScope
from ...core.dependencies import Ref
from ...core.job_scope import private_job
from ...enumeration import ComponentEnum
from ...schema.file_system import FileSystemError
from ...schema.python_execution import python_commands
from ..base_step import BaseStep


class ScopedStep(BaseStep):
    """Restrict the configured scope to the current Context Agent task, if any."""

    operation = ""

    def request_grant(self, file_system, scope):
        if run := current_run(self):
            if run.agent.file_system is not file_system:
                raise PermissionError("Wrong file system for this run")
            scope = scope.intersect(run.scope(self))
        return scope.with_stop_event(self.context.stop_event)


class FileSystemStep(ScopedStep):
    file_system = Ref(BaseFileSystem, ComponentEnum.FILE_SYSTEM)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.app_context is not None:
            resolve = self.app_context.app_config.workspace_path
            for key in ("read_paths", "write_paths", "batch_read_paths", "batch_write_paths", "session_paths"):
                paths = self.kwargs.get(key)
                if isinstance(paths, (list, tuple)):
                    self.kwargs[key] = [resolve(path) if isinstance(path, str) else path for path in paths]

    @staticmethod
    def configured_scope(options):
        return CallScope(
            read_paths=options.get("read_paths", []),
            write_paths=options.get("write_paths", []),
            commands=options.get("commands"),
            ops=options.get("ops"),
        )

    async def file_scope(self, allowed_paths, visible):
        fs = self.file_system
        options = self.kwargs
        batch = private_job.get() if self.context is None else current_run(self)
        if batch:
            options = {
                **options,
                "read_paths": [*options.get("read_paths", []), *options.get("batch_read_paths", [])],
                "write_paths": options.get("batch_write_paths", options.get("write_paths", [])),
            }
        scope = self.configured_scope(options)
        scope = scope.restrict(await fs.map_workspace_paths(allowed_paths))
        if fs.read_only:
            scope = replace(scope, write_paths=())
        if self.operation in ("shell", "python"):
            commands = fs.command_names
            if scope.commands is not None:
                commands &= scope.commands
            ops = fs.exposed_ops
            if scope.ops is not None:
                ops &= scope.ops
            if self.operation == "python":
                commands &= python_commands(ops)
            scope = replace(scope, commands=commands, ops=ops)
        return scope

    async def request_scope(self):
        from ...core.job_scope import tool_scope

        scope = await self.file_scope(self.context.get("_allowed_paths"), tool_scope.get())
        return self.request_grant(self.file_system, scope)

    async def invoke(self, payload, scope):
        return await getattr(self.file_system, self.operation)(payload, scope=scope)

    async def execute(self):
        assert self.context is not None
        key = self.kwargs.get("request_key")
        payload = self.context[key] if key else self.context.arguments
        scope = await self.request_scope()
        response = self.context.response
        try:
            result = await self.invoke(payload, scope)
        except FileSystemError as exc:
            response.success = False
            response.answer = exc.message
            response.metadata["file_system"] = {"error": exc.as_dict()}
            return response
        data = result.model_dump(mode="json")
        if self.operation in ("shell", "python"):
            response.success = result.exit_code == 0
            response.answer = result.render_text()
            response.metadata["reme_" + self.operation] = data
        else:
            response.answer = data
            response.metadata["file_system"] = {k: v for k, v in data.items() if k != "image_url"}
        return response
