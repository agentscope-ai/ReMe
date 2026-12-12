"""Execution with explicit nested authorization."""

from dataclasses import replace

from ...components.job import SequentialJob
from ...core.registry import R
from ...schema.python_execution import PythonRequest
from ...schema.shell import ShellRequest
from ._base import FileSystemStep


@R.register("fs_shell_step")
class ShellStep(FileSystemStep):
    operation, request_model = "shell", ShellRequest

    async def file_scope(self, allowed_paths, visible):
        shell = await super().file_scope(allowed_paths, visible)
        if self.app_context is None:
            return shell
        job = self.app_context.jobs.get("reme_python")
        if (
            "python" in shell.commands
            and shell.python_enabled
            and type(job) is SequentialJob
            and job.enabled
            and len(job.step_specs) == 1
            and (visible is None or job.enable_serve and job.name in visible)
        ):
            step, options = job.step_specs[0]
            python = step(**options) if step is PythonStep and not options.get("input_mapping") else None
            if python is not None and python.file_system is self.file_system:
                nested = await python.file_scope(job.kwargs.get("_allowed_paths"), visible)
                # Only the intersection can be reached through this shell.
                return replace(shell, ops=None, nested_python=shell.intersect(nested))
        return replace(shell, commands=shell.commands - {"python"}, ops=None, python_enabled=False)


@R.register("fs_python_step")
class PythonStep(FileSystemStep):
    operation, request_model = "python", PythonRequest
