"""Shell and Python share interpreter and workspace authorization."""

from dataclasses import replace

from reme_app import register
from reme.core.tools import tool_limits
from reme_app.utils import PromptHandler
from reme.plugins.file_system.schema.python_execution import PythonRequest
from reme.plugins.file_system.schema.shell import ShellRequest

from .. import CallScope
from ..components.file_system.shell.registry import (
    PYTHON_COMMANDS,
    SPECS,
    WRITE_COMMANDS,
    CommandRegistry,
)
from .base import FileSettings, FileSystemStep


@register("fs_shell_step")
class ShellStep(FileSystemStep):
    input_model = ShellRequest
    operation = "shell"

    def configured_scope(self, settings):
        scope = super().configured_scope(settings)
        files = tool_limits.get().get("_files")
        if files is not None and files.snapshot.storage is self.file_system.storage:
            scope = replace(scope, read_paths=(*scope.read_paths, *files.read_paths), snapshot=files.snapshot)
        return scope

    async def request_scope(self, ctx):
        shell = await super().request_scope(ctx)
        if shell.snapshot:
            shell = replace(shell, snapshot=shell.snapshot.for_scope(shell))
        if "python" not in shell.commands:
            return shell
        app = ctx.app
        name = app.registry.job_name("file-system.python")
        job = app.config.jobs[name] if name else None
        steps = job.steps if job and job.enabled else []
        step = steps[0] if len(steps) == 1 else {}
        if (
            step.get("backend") != "fs_python_step"
            or step.get("refs", {}).get("file_system", "default") != self.file_system.name
        ):
            return replace(shell, commands=shell.commands - {"python"}, python_enabled=False)
        settings = FileSettings.model_validate(step.get("settings", {}))
        nested = await self.restrict(ctx, super().configured_scope(settings), settings.allowed_paths)
        return replace(shell, nested_python=nested)


@register("fs_python_step")
class PythonStep(FileSystemStep):
    input_model = PythonRequest
    operation = "python"


def describe_execution(jobs, files, runtime, warning):
    """Describe only the commands that this deployment enables."""
    for name, cls in (("shell", ShellStep), ("python", PythonStep)):
        job = jobs.get(name)
        if not job or len(job.get("steps", [])) != 1:
            continue
        step = job["steps"][0]
        settings = step.get("settings", {})
        fs_name = step.get("refs", {}).get("file_system", "default")
        config = files.get(fs_name, {}).get("settings", {})
        writable = bool(settings.get("write_paths")) and not config.get("read_only", False)
        commands = CommandRegistry(config.get("commands"))
        available = CallScope(commands=FileSettings.model_validate(settings).commands).allowed_commands(
            commands.commands.keys()
        )
        enabled = name == "shell" and "python" in available and runtime != "disabled"
        expected = PYTHON_COMMANDS if name == "python" else SPECS.keys()
        if not enabled:
            expected = expected - {"python"}
        if not writable:
            expected = expected - WRITE_COMMANDS
        for language, field in (("en", "description"), ("zh", "description_zh")):
            prompt = PromptHandler.for_class(cls, language)
            if field not in job:
                text = prompt.prompt_format(
                    name + "_description", writable=writable, readonly=not writable, python=enabled
                )
                if not set(available).issuperset(expected):
                    allowed = ", ".join(sorted(available & expected))
                    text = (
                        text.splitlines()[0] + "\n" + prompt.prompt_format("allowed_commands", commands=allowed or "∅")
                    )
                job[field] = text
            if runtime == "host" and (name == "python" or enabled):
                # Do not advertise sandbox guarantees for a host interpreter.
                if name == "python":
                    job[field] = "Run Python code." if language == "en" else "执行 Python 代码。"
                else:
                    job[field] = "\n".join(line for line in job[field].splitlines() if "WASI" not in line)
                job[field] += "\n" + warning
