"""Execution with explicit nested authorization."""

import shlex
from dataclasses import replace

from ...components.connector.harness.sessions import check_generation
from ...components.context_agent import ContextRun
from ...components.file_system import CallScope, ReadOnlyTree
from ...schema.file_path import PathGrant, RemePath
from ...schema.file_system import FileSystemError

from ...jobs import SequentialJob
from ...core.registry import R
from ._base import FileSystemStep, session_roots


@R.register("fs_shell_step")
class ShellStep(FileSystemStep):
    config_keys = FileSystemStep.config_keys | {"commands", "session_sources", "skill_roots"}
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
        if "skill_roots" in options:
            options["skill_roots"] = tuple(PathGrant(path) for path in options["skill_roots"])
        return options

    def citation_path(self, cmd):
        """Identify the source of an explicit external citation without granting access to it."""
        roots = self.kwargs.get("session_sources", ())
        try:
            paths = (
                RemePath.parse(arg)
                for arg in shlex.split(cmd)
                if arg.startswith("remefs://") and arg.endswith("/messages.jsonl")
            )
            (path,) = {candidate for candidate in paths if candidate.parent.parent in roots}
        except (ValueError, FileSystemError) as exc:
            raise FileSystemError("invalid_request", "Specify one session JSONL path per citation") from exc
        return path

    async def invoke(self, payload, scope):
        run = ContextRun.current(self)
        cmd = payload["cmd"]
        if run and "expected_generation" in payload:
            raise FileSystemError("invalid_request", "Omit expected_generation for this call")
        if run and run.inbox_read and cmd in run.parts.paths:
            result = await super().invoke(payload, scope)
            run.record_read(cmd, result)
            return result
        turns = []
        if run and cmd in run.commands:
            item = run.commands[cmd]
            if cmd in run.parts.sources:
                scope.require(run.parts.sources[cmd])
                path = RemePath.parse(item["resource_path"])
            else:
                path = scope.require(item["resource_path"])
            generation = item["generation"]
            key = f"{item['harness']}/{item['session_id']}"
            turns = [ref["item"] for ref in run.refs if ref["item"]["session_key"] == key]
        elif "expected_generation" in payload:
            path = scope.require(self.citation_path(cmd))
            payload = dict(payload)
            generation = payload.pop("expected_generation")
        else:
            return await super().invoke(payload, scope)

        blob = await check_generation(self.file_system, path, generation, turns=turns)
        if run:
            run.validate()
        if not run or cmd not in run.parts.sources:
            snapshot = ReadOnlyTree(self.file_system.storage, path.parent, {path: blob})
            scope = scope.intersect(CallScope([PathGrant(path, recursive=False)], snapshot=snapshot))
        result = await super().invoke(payload, scope)
        if run:
            run.record_read(cmd, result)
        return result

    async def file_scope(self, allowed_paths):
        run = ContextRun.current(self) if self.app_context else None
        scope = self.configured_scope(self.kwargs)
        if run and run.skill_paths:
            roots = self.kwargs.get("skill_roots", ())
            paths = [s for s in run.skill_paths if any(r.covers(s.path) for r in roots)]
            scope = replace(scope, read_paths=(*scope.read_paths, *paths))
        shell = await self.restrict(scope, allowed_paths)
        if not self.app_context or "python" not in shell.commands:
            return shell
        job = self.app_context.jobs.get("python")
        # Publishing a second Job is optional. If configured, its restrictions
        # apply even when Python is hidden from the transport or the agent.
        if job is None:
            return shell
        step = job.single_step if type(job) is SequentialJob else None
        if (
            job.enabled
            and step
            and step.implementation is PythonStep
            and step.options.get("file_system", "default") == self.file_system.name
        ):
            scope = PythonStep.configured_scope(step.options)
            nested = await self.restrict(scope, job.allowed_paths)
            return replace(shell, nested_python=nested)
        return replace(shell, commands=shell.commands - {"python"}, python_enabled=False)


@R.register("fs_python_step")
class PythonStep(FileSystemStep):
    config_keys = FileSystemStep.config_keys | {"commands"}
    operation = "python"
