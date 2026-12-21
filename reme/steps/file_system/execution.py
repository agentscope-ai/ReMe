"""Execution with explicit nested authorization."""

import shlex
from dataclasses import replace
from functools import cached_property

from ...components.connector.harness.sessions import check_generation
from ...components.context_agent.control import current_run
from ...schema.file_path import PathGrant, RemePath
from ...schema.file_system import FileSystemError

from ...jobs import SequentialJob
from ...core.job_scope import visible_jobs
from ...core.registry import R
from ._base import FileSystemStep, session_roots


class ExecutionStep(FileSystemStep):
    def get_description(self, scope=None):
        writable = scope is None and bool(self.kwargs.get("write_paths")) and not self.file_system.read_only
        return self.prompt.prompt_format(f"{self.operation}_description", writable=writable, readonly=not writable)


@R.register("fs_shell_step")
class ShellStep(ExecutionStep):
    operation = "shell"

    @staticmethod
    def get_parameters(parameters, scope):
        if scope is not None:
            parameters.get("properties", {}).pop("expected_generation", None)
        return parameters

    @classmethod
    def prepare_options(cls, context, options):
        options = super().prepare_options(context, options)
        if "session_sources" in options:
            options["session_sources"] = session_roots(context, options["session_sources"])
        return options

    @cached_property
    def session_paths(self):
        roots = self.kwargs.get("session_sources", ())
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
        run = current_run(self)
        if run and "expected_generation" in payload:
            raise FileSystemError("invalid_request", "Omit expected_generation for this call")
        paths = self.session_paths
        if not paths and "expected_generation" not in payload:
            return await super().invoke(payload, scope)
        if len(paths) != 1:
            raise FileSystemError("invalid_request", "Specify one session JSONL path per citation")
        path = scope.require(paths[0])
        payload = dict(payload)
        generation = payload.pop("expected_generation", None)
        cmd = payload["cmd"]
        async with self.app_context.job_guard("context.resources"):
            if run:
                if not run.opened or cmd not in run.commands:
                    raise PermissionError("Read the current Inbox before opening source messages")
                generation = run.commands[cmd]["generation"]
            if not generation:
                raise FileSystemError("invalid_request", "Session citations require expected_generation")
            version = await check_generation(self.file_system, path, generation)
            if run:
                # Appends keep the generation but change the file version. Recheck the selected turns.
                if run.versions.get(str(path)) != version:
                    await run.read()
                run.validate()
            return await super().invoke(payload, scope)

    async def file_scope(self, allowed_paths):
        shell = await super().file_scope(allowed_paths)
        if not self.app_context or "python" not in shell.commands:
            return shell
        job = self.app_context.jobs.get("python")
        step = job.single_step if type(job) is SequentialJob else None
        if (
            current_run(self) is None
            and shell.python_enabled
            and step
            and step.implementation is PythonStep
            and step.options.get("file_system", "default") == self.file_system.name
            and "python" in visible_jobs(self.app_context)
        ):
            scope = PythonStep.configured_scope(self.scope_options(step.options))
            nested = await self.restrict(scope, job.kwargs.get("_allowed_paths"), "python")
            return replace(shell, ops=None, nested_python=shell.intersect(nested))
        return replace(shell, commands=shell.commands - {"python"}, ops=None, python_enabled=False)


@R.register("fs_python_step")
class PythonStep(ExecutionStep):
    operation = "python"
