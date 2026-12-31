"""Apply workspace and Job permissions to file operations."""

from dataclasses import replace

from pydantic import Field, field_validator

from reme_app import FlowError, Ref
from reme.core.schema.file_system_error import FileSystemError
from reme.core import BaseStep, StepSettings

from .. import CallScope, FileSystem
from ..components.file_system.shell.registry import validate_commands


class FileSettings(StepSettings):
    read_paths: list[str] = Field(default_factory=list)
    write_paths: list[str] = Field(default_factory=list)
    commands: list[str] | None = None

    @field_validator("commands")
    @classmethod
    def known_commands(cls, value):
        validate_commands(value)
        return value


class FileSystemStep(BaseStep):
    operation = ""
    settings_model = FileSettings
    file_system = Ref(FileSystem)

    def configured_scope(self, settings):
        resolve = self.file_system.workspace_dirs.workspace_path
        return CallScope(
            read_paths=[resolve(path) for path in settings.read_paths],
            write_paths=[resolve(path) for path in settings.write_paths],
            commands=settings.commands,
        )

    async def request_scope(self, ctx):
        scope = self.configured_scope(self.settings)
        scope = await self.restrict(ctx, scope, self.allowed_paths(ctx))
        return scope.with_stop_event(ctx.cancelled)

    async def restrict(self, ctx, scope, allowed_paths):
        fs = self.file_system
        scope = scope.restrict(await fs.resolve_allowed_paths(allowed_paths))
        if fs.read_only:
            scope = replace(scope, write_paths=())
        if self.operation in ("shell", "python"):
            # The remote CLI uses HTTP. Nested tools and MCP receive bounded previews.
            caller = ctx.caller
            capture = (
                caller is not None and caller.protocol in ("http", "cli") and "parent_execution_id" not in ctx.execution
            )
            scope = replace(scope, commands=scope.allowed_commands(fs.command_names), capture_output=capture)
        return scope

    async def execute(self, ctx):
        try:
            scope = await self.request_scope(ctx)
            return await self.execute_scoped(ctx, scope)
        except PermissionError as exc:
            raise FlowError("forbidden", "File operation is not permitted") from exc
        except FileSystemError as exc:
            ctx.metadata["file_system"] = {"error": exc.as_dict()}
            raise FlowError(exc.code, exc.message) from exc

    async def execute_scoped(self, ctx, scope):
        result = await getattr(self.file_system, self.operation)(ctx.request, scope=scope)
        data = result.model_dump(mode="json")
        if self.operation in ("shell", "python"):
            ctx.metadata["reme_" + self.operation] = data
            if result.exit_code:
                raise FlowError("command_failed", result.render_text())
            return result.render_text()
        ctx.metadata["file_system"] = {k: v for k, v in data.items() if k != "image_url"}
        return data
