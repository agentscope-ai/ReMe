"""Execution with explicit nested authorization."""

import shlex
from dataclasses import replace
from functools import cached_property

from ...components.connector.harness.sessions import check_generation
from ...components.context_agent.control import current_run
from ...schema.file_path import PathGrant, RemePath
from ...schema.file_system import FileSystemError

from ...jobs import SequentialJob
from ...core.registry import R
from ._base import FileSystemStep


@R.register("fs_shell_step")
class ShellStep(FileSystemStep):
    operation = "shell"

    @cached_property
    def session_paths(self):
        roots = tuple(map(RemePath.parse, self.kwargs.get("session_paths", ())))
        if not roots:
            return ()
        try:
            paths = (
                RemePath.parse(arg)
                for arg in shlex.split(self.context["cmd"])
                if arg.startswith("remefs://") and arg.endswith(".jsonl")
            )
            return tuple(dict.fromkeys(path for path in paths if path.parent in roots))
        except (ValueError, FileSystemError):
            return ()

    def configured_scope(self, options):
        scope = super().configured_scope(options)
        grants = [PathGrant(p, recursive=False) for p in self.session_paths]
        return replace(scope, read_paths=(*scope.read_paths, *grants))

    async def invoke(self, payload, scope):
        paths = self.session_paths
        if not paths and "expected_generation" not in payload:
            return await super().invoke(payload, scope)
        if len(paths) != 1:
            raise FileSystemError("invalid_request", "Specify one session JSONL path per citation")
        path = scope.require(paths[0])
        payload = dict(payload)
        generation = payload.pop("expected_generation", None)
        run = current_run(self)
        cmd = payload["cmd"]
        async with self.app_context.job_guard("context.resources"):
            if run:
                if not run.opened or cmd not in run.commands:
                    raise PermissionError("Read the current Inbox before opening source messages")
                expected = run.commands[cmd]["generation"]
                if generation is not None and generation != expected:
                    raise FileSystemError("source_expired", "The citation does not match the current Inbox")
                generation = expected
            if not generation:
                raise FileSystemError("invalid_request", "Session citations require expected_generation")
            version = await check_generation(self.file_system, path, generation)
            if run:
                # Appends keep the generation but change the file version. Recheck the selected turns.
                if run.versions.get(str(path)) != version:
                    await run.read()
                run.validate()
            return await super().invoke(payload, scope)

    async def file_scope(self, allowed_paths, visible):
        shell = await super().file_scope(allowed_paths, visible)
        if self.app_context is None:
            return shell
        job = self.app_context.jobs.get("python")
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
    operation = "python"
