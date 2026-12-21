"""Static preflight and invocation-owned execution of shell programs."""

import asyncio
import time
from dataclasses import dataclass, replace

from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError
from ....schema.shell import ShellResult
from ..runtime.engine import (
    EarlyClose,
    OutputCollector,
    Pipe,
    bytes_source,
    captured_output,
    close_source,
    consumes_all,
)
from ..runtime.files import ScopedFileOps
from . import xargs
from .parser import Assignment, Command, Control, For, If, Pipeline
from .paths import expand_pattern
from .preflight import Preflight
from .registry import help_text
from .words import DYNAMIC, HereDocument, Word, assign, syntax


@dataclass(frozen=True)
class Status:
    code: int = 0
    error: dict | None = None


@dataclass(frozen=True)
class Stage:
    command: list[str] | For | If
    source: str | bytes | None = None
    target: tuple[str, str] | None = None
    discard_stderr: bool = False
    in_place: bool = False
    drains_stdin: bool = False


def _lookup_failure(exc):
    return isinstance(exc, FileSystemError) and exc.code in {"not_found", "not_directory", "is_directory"}


class LoopControl(Exception):
    def __init__(self, kind):
        self.kind = kind


class Executor:
    def __init__(self, fs, parser, registry):
        self.fs, self.parser, self.registry = fs, parser, registry

    async def validate_argv(self, argv, call, *, depth=0):
        try:
            return await self._validate_argv(argv, call, depth=depth)
        except (ValueError, RecursionError) as exc:
            raise FileSystemError("invalid_arguments", str(exc)) from exc

    async def _validate_argv(self, argv, call, *, depth=0):
        if depth > call.limits.max_loop_depth:
            raise syntax("command nesting exceeds max_loop_depth")
        key = tuple(argv)
        if key in call.command_plans:
            self.registry.require(argv[0], call.scope)
            command, plan = call.command_plans[key]
        else:
            command = self.registry.parse(argv[0], argv[1:], call.scope)
            plan = None if command.help_requested else command.spec.prepare(command)
        if command.name == "python" and DYNAMIC in str(command.options.get("c", "")):
            raise syntax("Python code must be static")
        if plan is not None:
            for field in ("program", "scripts", "format"):
                if DYNAMIC in str(plan.configuration.get(field, "")):
                    raise syntax("programs and format strings must be static")
            await self.fs.engine.validate(plan.kind, plan.configuration, call)
        elif command.name == "xargs" and not command.help_requested:
            target = xargs.argv(command, [DYNAMIC], call.limits)
            if DYNAMIC in target[0]:
                raise syntax("xargs target must be static")
            await self.validate_argv(target, call, depth=depth + 1)
        call.command_plans[key] = command, plan
        return command, plan

    @staticmethod
    def allows_stdin(command, plan):
        return plan is not None or command.name in {"cat", "rg", "grep"}

    async def prepare(self, request, call):
        if len(request.cmd.encode()) > call.limits.max_cmd_bytes:
            raise FileSystemError("limit_exceeded", "max_cmd_bytes exceeded")
        program = self.parser.parse(request.cmd, max_depth=call.limits.max_loop_depth)
        await Preflight(self, call).program(program, {})
        return program

    async def resolve(self, word, call, variables):
        """Run each substitution once, keeping its stdout a single literal part."""
        if all(part.program is None for part in word.parts):
            return word, Status()
        parts = []
        status = Status()
        remaining = min(call.limits.max_cmd_bytes, call.limits.display_bytes)
        for part in word.parts:
            if part.program is None:
                parts.append(part)
                continue
            data = bytearray()

            async def capture(chunk):
                if len(data) + len(chunk) > remaining:
                    raise FileSystemError("limit_exceeded", "command substitution output limit exceeded")
                call.consume("max_pipe_bytes", len(chunk))
                data.extend(chunk)

            status = await self.program(part.program, call, capture, variables.copy())
            remaining -= len(data)
            if b"\0" in data:
                raise syntax("command substitution cannot contain NUL")
            try:
                text = data.rstrip(b"\n").decode()
            except UnicodeDecodeError as exc:
                raise syntax("command substitution requires UTF-8 text") from exc
            parts.append(replace(part, text=text))
        return Word(tuple(parts)), status

    async def expand(self, words, call, variables, positions=None):
        argv, after_options = [], False
        paths = set(positions) if positions is not None else None
        budget = call.limits.max_cmd_bytes
        for index, word in enumerate(words):
            # Loop values have no argument roles. A variable can supply the URI prefix.
            is_path = index in paths if paths is not None else word.expand(variables, budget)[0].startswith("remefs://")
            for variant in word.variants(call.limits) if is_path else (word,):
                value, pattern, glob = variant.expand(variables, budget)
                budget -= len(value.encode())
                if paths is not None:
                    variant.check_option(value, after_options)
                    after_options |= value == "--"
                if glob and is_path:
                    try:
                        matches = await expand_pattern(pattern, ScopedFileOps(call))
                    except FileSystemError as exc:
                        if exc.code != "not_found":
                            raise
                        matches = []
                    argv.extend(matches or [value])
                else:
                    argv.append(value)
        return argv

    async def run(self, program, call, *, capture=True):
        started = time.monotonic()
        first_stage = len(call.stages)
        output = OutputCollector(call.limits.display_bytes)
        if capture:
            call.stdout = output
            call.stderr = OutputCollector(call.limits.display_bytes, keep_tail=True)
        status = await self.program(program, call, output, {})
        return ShellResult(
            exit_code=status.code,
            error=status.error,
            images=call.images,
            **captured_output(output, call.stderr, call.limits.display_bytes),
            changed_paths=list(call.changed_paths),
            stages=call.stages[first_stage:],
            duration_ms=(time.monotonic() - started) * 1000,
        )

    async def program(self, program, call, emit, variables):
        status = Status()
        for connector, node in program:
            call.check()
            if connector == "&&" and status.code != 0 or connector == "||" and status.code == 0:
                continue
            if isinstance(node, Assignment):
                call.consume("max_commands")
                value, status = await self.resolve(node.value, call, variables)
                limit = call.limits.max_cmd_bytes
                assign(variables, node.name, value.expand(variables, limit)[0], limit)
            elif isinstance(node, Control):
                raise LoopControl(node.kind)
            elif isinstance(node, Pipeline):
                status = await self.pipeline(node, call, emit, variables)
            else:
                status = await self.block(node, call, emit, variables)
        return status

    async def block(self, node, call, emit, variables):
        if isinstance(node, If):
            for condition, body in node.branches:
                if (await self.program(condition, call, emit, variables)).code == 0:
                    return await self.program(body, call, emit, variables)
            return await self.program(node.otherwise, call, emit, variables)

        words = [(await self.resolve(word, call, variables))[0] for word in node.values]
        values = await self.expand(words, call, variables)
        status = Status()
        previous = variables.get(node.name)
        try:
            for value in values:
                call.consume("max_loop_iterations")
                variables[node.name] = value
                try:
                    status = await self.program(node.body, call, emit, variables)
                except LoopControl as signal:
                    status = Status()
                    if signal.kind == "break":
                        break
        finally:
            if previous is not None:
                variables[node.name] = previous
            else:
                variables.pop(node.name, None)
        return status

    async def run_argv(self, argv, call, stdin, emit, *, has_input=False):
        call.consume("max_commands")
        command, plan = await self.validate_argv(argv, call)
        if command.help_requested:
            await emit(help_text(command.name, writable=bool(call.scope.write_paths)).encode())
            return 0
        for index in command.path_positions(plan):
            if argv[index] != "-" or not self.allows_stdin(command, plan):
                RemePath.parse(argv[index])
        if has_input and command.name == "rg" and not plan.paths and "files" not in command.options:
            # A cached plan is shared across invocations with different input sources.
            plan = replace(plan, paths=("-",))
        return await command.spec.execute(command, call, stdin, emit, plan)

    async def redirection(self, word, call, variables):
        resolved, _ = await self.resolve(word, call, variables)
        paths = await self.expand((resolved,), call, variables, (0,))
        if len(paths) != 1:
            raise syntax("ambiguous redirection")
        return paths[0]

    async def stage(self, command, call, variables):
        if not isinstance(command, Command):
            return Stage(command)
        words = []
        raw = []
        remaining = call.limits.max_cmd_bytes
        for word in command.words:
            resolved, _ = await self.resolve(word, call, variables)
            value = resolved.expand(variables, remaining)[0]
            remaining -= len(value.encode())
            words.append(resolved)
            raw.append(value)
        parsed, plan = await self.validate_argv(raw, call)
        argv = await self.expand(words, call, variables, parsed.path_positions(plan))
        source = target = None
        if isinstance(command.input, HereDocument):
            body, _ = await self.resolve(command.input.body, call, variables)
            source = body.expand(variables, call.limits.max_cmd_bytes)[0].encode()
        elif command.input is not None:
            source = await self.redirection(command.input, call, variables)
            call.scope.require(source)
        if command.output:
            path = await self.redirection(command.output[1], call, variables)
            call.scope.require(path, write=True)
            target = command.output[0], path
        # Only propagate full consumption through filters known to drain stdin.
        drains = (
            plan is not None
            and parsed.name in ("grep", "rg", "sort")
            and not plan.paths
            and not parsed.options.keys() & {"q", "l", "m", "files"}
            and argv == raw
        )
        return Stage(argv, source, target, command.discard_stderr, parsed.in_place, drains)

    async def pipeline(self, node: Pipeline, call, emit, variables):
        commands = [await self.stage(command, call, variables) for command in node.commands]
        pipes = []
        consume_all = consumes_all(emit)
        for stage in reversed(commands[1:]):
            consume_all = consume_all and stage.drains_stdin
            pipes.append(Pipe(call, consume_all=consume_all))
        pipes.reverse()
        statuses = [Status()] * len(commands)
        stages = []
        for stage in commands:
            if isinstance(stage.command, list):
                name = stage.command[0]
                kind = "content" if stage.in_place else self.registry.commands[name].op_kind
            else:
                name = "for" if isinstance(stage.command, For) else "if"
                kind = "control"
            stages.append({"command": name, "op_kind": kind, "exit_code": None, "early_closed": False})
        call.stages.extend(stages)
        # Read-only pipelines use the last command's status. Writers require complete input.
        read_only = commands[-1].target is None and all(stage["op_kind"] == "read" for stage in stages)
        staged = bytearray()
        workers = []

        async def redirect_output(data):
            if len(staged) + len(data) > call.limits.max_redirect_bytes:
                raise FileSystemError("limit_exceeded", "max_redirect_bytes exceeded")
            staged.extend(data)

        async def execute(index):
            stage = commands[index]
            source = stage.source
            if index:
                stdin = pipes[index - 1]
            elif isinstance(source, str):
                stdin = ScopedFileOps(call).read_bytes(source)
            else:
                stdin = bytes_source(source or b"")
            writer = redirect_output if stage.target else pipes[index] if index < len(pipes) else emit
            if stage.discard_stderr:
                call.silence_stderr()
            try:
                if isinstance(stage.command, list):
                    code = await self.run_argv(
                        stage.command, call, stdin, writer, has_input=index > 0 or source is not None
                    )
                    statuses[index] = Status(code)
                else:
                    statuses[index] = await self.block(stage.command, call, writer, variables.copy())
                stages[index]["exit_code"] = statuses[index].code
            except EarlyClose:
                stages[index].update(exit_code=0, early_closed=True)
                if index == len(pipes):
                    # A downstream reader closed the enclosing compound pipeline.
                    raise
            except Exception as exc:
                stages[index]["exit_code"] = 2
                if not _lookup_failure(exc):
                    raise
                statuses[index] = Status(2, exc.as_dict())
                stages[index]["error"] = statuses[index].error
                await call.write_stderr((exc.message + "\n").encode())
            finally:
                # Stop siblings before closing a failed input. A writer such as tee
                # must not see a normal EOF and publish incomplete data.
                if not read_only and statuses[index].error:
                    for worker in workers:
                        if worker is not asyncio.current_task():
                            worker.cancel()
                if stages[index]["exit_code"] is None:
                    stages[index]["exit_code"] = 130
                await close_source(stdin)
            # On cancellation or a fatal error, TaskGroup stops the readers instead.
            if index < len(pipes):
                try:
                    await pipes[index].finish()
                except EarlyClose:
                    stages[index]["early_closed"] = True

        try:
            async with asyncio.TaskGroup() as tasks:
                for index in range(len(commands)):
                    workers.append(tasks.create_task(execute(index)))
        except ExceptionGroup as group:
            raise group.exceptions[0] from group
        finally:
            for pipe in pipes:
                await pipe.aclose()
        if not read_only:
            for status in statuses:
                if status.error:
                    return status
        if commands[-1].target is not None:
            operator, target = commands[-1].target
            mode = "append" if operator == ">>" else "replace"
            await self.fs.operations.write_bytes(target, bytes(staged), call, mode=mode)
        return statuses[-1]
