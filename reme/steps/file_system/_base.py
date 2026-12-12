"""Shared request validation and response handling for FileSystem Steps."""

from dataclasses import replace

from ...components.file_system import BaseFileSystem, CallScope
from ...core.dependencies import Ref
from ...enumeration import ComponentEnum
from ...schema.file_system import FileSystemError
from ..base_step import BaseStep


class ScopedStep(BaseStep):
    """Apply the session's original grant to each newly constructed Step."""

    tool_limits = None

    async def session_grants(self, job_name, visible, owners, previous):
        """Intersect every trusted ceiling and preserve the original session policy."""
        paths = owners[0].get("_allowed_paths")
        current = await self.tool_grants(paths, visible)
        for owner in owners[1:]:
            allowed = owner.get("_allowed_paths")
            if allowed is not None and paths != allowed:
                ceiling = await self.tool_grants(allowed, visible)
                current = {key: scope.intersect(ceiling[key]) for key, scope in current.items()}
                paths = allowed
        if previous is None:
            return {key: scope.binding() for key, scope in current.items()}
        if previous.keys() != current.keys():
            raise ValueError(f"The storage bound to {job_name} changed; start a new session")
        for key, scope in previous.items():
            CallScope.from_binding(scope).require_available(current[key], job_name)
        return previous

    def bound_scope(self, key, scope):
        """Apply the first turn's ceiling to this freshly constructed Step."""
        if self.tool_limits is None:
            return scope

        return scope.intersect(CallScope.from_binding(self.tool_limits[key]))


class FileSystemStep(ScopedStep):
    file_system = Ref(BaseFileSystem, ComponentEnum.FILE_SYSTEM)
    request_model = None
    operation = ""

    @staticmethod
    def configured_scope(options):
        return CallScope.from_config(
            read_paths=options.get("read_paths", []),
            write_paths=options.get("write_paths", []),
            commands=options.get("commands"),
            ops=options.get("ops"),
        )

    async def file_scope(self, allowed_paths, visible):
        fs = self.file_system
        scope = self.configured_scope(self.kwargs)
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
                commands -= {"python"}
                if "command" not in ops:
                    commands &= {{"grep": "rg"}.get(op, op) for op in ops & {"ls", "stat", "find", "grep"}}
            scope = replace(scope, commands=commands, ops=ops)
        return scope

    async def tool_grants(self, allowed_paths, visible):
        return {self.file_system.grant_key: await self.file_scope(allowed_paths, visible)}

    async def request_scope(self):
        from ...core.job_scope import tool_scope

        scope = await self.file_scope(self.context.get("_allowed_paths"), tool_scope.get())
        return self.bound_scope(self.file_system.grant_key, scope).with_stop_event(self.context.stop_event)

    async def execute(self):
        assert self.context is not None
        key = self.kwargs.get("request_key")
        payload = self.context[key] if key else self.context.arguments
        request = self.request_model.model_validate(payload)
        scope = await self.request_scope()
        response = self.context.response
        try:
            result = await getattr(self.file_system, self.operation)(request, scope=scope)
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
