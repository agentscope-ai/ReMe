"""Shared request validation and response handling for FileSystem Steps."""

from dataclasses import replace

from ...components.context_agent.control import current_run
from ...components.file_system import FileSystem, CallScope
from ...core.dependencies import Ref
from ...enumeration import ComponentEnum
from ...schema.file_system import FileSystemError
from ...schema.python_execution import python_commands
from ..base_step import BaseStep


def session_roots(context, sources):
    root = context.app_config.workspace_path("resource_dir")
    return tuple(root.child(name) for name in sources)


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
    file_system = Ref(FileSystem, ComponentEnum.FILE_SYSTEM)

    @classmethod
    def prepare_options(cls, context, options):
        for key in ("read_paths", "write_paths", "batch_read_paths", "batch_write_paths"):
            if key in options:
                options[key] = tuple(context.app_config.workspace_path(p) for p in options[key])
        return options

    @staticmethod
    def configured_scope(options):
        return CallScope(
            read_paths=options.get("read_paths", []),
            write_paths=options.get("write_paths", []),
            commands=options.get("commands"),
            ops=options.get("ops"),
        )

    def scope_options(self, options):
        if not current_run(self):
            return options
        return {
            **options,
            "read_paths": [*options.get("read_paths", []), *options.get("batch_read_paths", [])],
            "write_paths": options.get("batch_write_paths", options.get("write_paths", [])),
        }

    async def file_scope(self, allowed_paths):
        scope = self.configured_scope(self.scope_options(self.kwargs))
        return await self.restrict(scope, allowed_paths, self.operation)

    async def restrict(self, scope, allowed_paths, operation):
        fs = self.file_system
        scope = scope.restrict(await fs.map_workspace_paths(allowed_paths))
        if fs.read_only:
            scope = replace(scope, write_paths=())
        if operation in ("shell", "python"):
            commands = fs.command_names
            if scope.commands is not None:
                commands &= scope.commands
            ops = fs.exposed_ops
            if scope.ops is not None:
                ops &= scope.ops
            if operation == "python":
                commands &= python_commands(ops)
            scope = replace(scope, commands=commands, ops=ops)
        return scope

    async def request_scope(self):
        scope = await self.file_scope(self.context.get("_allowed_paths"))
        return self.request_grant(self.file_system, scope)

    async def invoke(self, payload, scope):
        return await getattr(self.file_system, self.operation)(payload, scope=scope)

    async def execute(self):
        assert self.context is not None
        scope = await self.request_scope()
        try:
            return await self.execute_scoped(scope)
        except FileSystemError as exc:
            response = self.context.response
            response.success = False
            response.answer = exc.message
            response.metadata["file_system"] = {"error": exc.as_dict()}
            return response

    async def execute_scoped(self, scope):
        result = await self.invoke(self.context.arguments, scope)
        response = self.context.response
        data = result.model_dump(mode="json")
        if self.operation in ("shell", "python"):
            response.success = result.exit_code == 0
            response.answer = result.render_text()
            response.metadata["reme_" + self.operation] = data
        else:
            response.answer = data
            response.metadata["file_system"] = {k: v for k, v in data.items() if k != "image_url"}
        return response
