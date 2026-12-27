"""Shell and Python share interpreter and workspace authorization."""

from dataclasses import replace

from reme.app import register
from reme.core.job_scope import current_run
from reme.core.prompt import PromptHandler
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

    async def invoke(self, payload, scope):
        run = current_run(self.ctx)
        if run is None:
            return await super().invoke(payload, scope)
        cmd = payload.cmd
        result = await super().invoke(payload, await run.shell_scope(cmd, scope))
        run.record_read(cmd, result)
        return result

    async def file_scope(self, allowed_paths):
        run = current_run(self.ctx)
        scope = self.configured_scope(self.settings)
        if run:
            scope = run.with_skills(scope, self.settings.skill_roots)
        shell = await self.restrict(scope, allowed_paths)
        job_name = self.ctx.app.job_manager.aliases.get("file-system.python")
        job = self.ctx.app.config.jobs.get(job_name)
        if "python" not in shell.commands:
            return shell
        step = job.steps[0] if job and len(job.steps) == 1 else {}
        if (
            not job
            or not job.enabled
            or step.get("backend") != "file-system.fs_python_step"
            or step.get("refs", {}).get("file_system", "default").split(".")[-1] != self.file_system.name
        ):
            return replace(shell, commands=shell.commands - {"python"}, python_enabled=False)
        settings = FileSettings.model_validate(step.get("settings", {}))
        nested = await self.restrict(self.configured_scope(settings), settings.allowed_paths)
        return replace(shell, nested_python=nested)


@register("fs_python_step")
class PythonStep(FileSystemStep):
    input_model = PythonRequest
    operation = "python"


def describe_execution(merged, aliases, runtime, warning):
    """Describe only the commands that this deployment enables."""
    jobs = merged["jobs"]
    files = merged.get("components", {}).get("file_system", {})
    for name, cls in (("shell", ShellStep), ("python", PythonStep)):
        job = jobs.get(aliases.get("file-system." + name))
        if not job or len(job.get("steps", [])) != 1:
            continue
        step = job["steps"][0]
        settings = step.get("settings", {})
        fs_name = step.get("refs", {}).get("file_system", "default").rpartition(".")[2]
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
