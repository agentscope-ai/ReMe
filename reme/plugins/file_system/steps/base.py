"""Limit file access to the intersection of service, job and active agent grants."""

from dataclasses import replace

from pydantic import Field, field_validator

from reme.app import FlowError, Ref
from reme.app.core.access.policy import current_caller
from reme.core.job_scope import current_run
from reme.core.schema.file_system_error import FileSystemError
from reme.core.step import BaseStep, StepSettings

from .. import CallScope, FileSystem
from ..components.file_system.shell.registry import validate_commands


class ScopedStep(BaseStep):
    operation = ""

    def request_grant(self, file_system, scope):
        if run := current_run(self.ctx):
            scope = run.grant(file_system, self.operation, self.ctx.request, scope)
        return scope.with_stop_event(self.ctx.cancelled)


class FileSettings(StepSettings):
    read_paths: list[str] = Field(default_factory=list)
    write_paths: list[str] = Field(default_factory=list)
    commands: list[str] | None = None
    skill_roots: list[str] = Field(default_factory=list)

    @field_validator("commands")
    @classmethod
    def known_commands(cls, value):
        validate_commands(value)
        return value


class FileSystemStep(ScopedStep):
    settings_model = FileSettings
    file_system = Ref(FileSystem)

    def configured_scope(self, settings):
        resolve = self.file_system.workspace_dirs.workspace_path
        return CallScope(
            read_paths=[resolve(path) for path in settings.read_paths],
            write_paths=[resolve(path) for path in settings.write_paths],
            commands=settings.commands,
        )

    async def file_scope(self, allowed_paths):
        return await self.restrict(self.configured_scope(self.settings), allowed_paths)

    async def restrict(self, scope, allowed_paths):
        fs = self.file_system
        scope = scope.restrict(await fs.resolve_allowed_paths(allowed_paths))
        if fs.read_only:
            scope = replace(scope, write_paths=())
        if self.operation in ("shell", "python"):
            # The remote CLI uses HTTP. Nested tools and MCP receive bounded previews.
            caller = current_caller.get()
            capture = (
                caller is not None
                and caller.protocol in ("http", "cli")
                and "parent_execution_id" not in self.ctx.execution
            )
            scope = replace(scope, commands=scope.allowed_commands(fs.command_names), capture_output=capture)
        return scope

    async def request_scope(self):
        scope = await self.file_scope(self.allowed_paths)
        return self.request_grant(self.file_system, scope)

    async def invoke(self, payload, scope):
        return await getattr(self.file_system, self.operation)(payload, scope=scope)

    async def execute(self, ctx):
        self.ctx = ctx
        try:
            scope = await self.request_scope()
            if scope.write_paths and (run := current_run(ctx)):
                scope = await run.prepare_write(scope)
            return await self.execute_scoped(scope)
        except PermissionError as exc:
            raise FlowError("forbidden", "File operation is not permitted") from exc
        except FileSystemError as exc:
            ctx.metadata["file_system"] = {"error": exc.as_dict()}
            raise FlowError(exc.code, exc.message) from exc

    async def execute_scoped(self, scope):
        result = await self.invoke(self.ctx.request, scope)
        data = result.model_dump(mode="json")
        if self.operation in ("shell", "python"):
            self.ctx.metadata["reme_" + self.operation] = data
            if result.exit_code:
                raise FlowError("command_failed", result.render_text())
            return result.render_text()
        self.ctx.metadata["file_system"] = {k: v for k, v in data.items() if k != "image_url"}
        return data
