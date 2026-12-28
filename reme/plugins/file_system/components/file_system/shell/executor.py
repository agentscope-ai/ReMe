"""Static preflight and invocation-owned execution of shell programs."""

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.runtime.files import ScopedFileOps
from reme.plugins.file_system.runtime.text import bytes_source

from ..engine import EarlyClose, Pipe, close_source, consumes_all
from ..operations import OperandFailure
from . import xargs
from .parser import (
    Assignment,
    Command,
    Control,
    For,
    If,
    Noclobber,
    Parser,
    Pipeline,
    Stderr,
)
from .paths import PER_OPERAND, check_trailing_slash, expand_pattern
from .preflight import Preflight
from .registry import CommandRegistry, help_text
from .words import DYNAMIC, HereDocument, Part, Word, assign, syntax

if TYPE_CHECKING:
    from ..service import FileSystem


@dataclass(frozen=True)
class Status:
    code: int = 0
    error: dict | None = None
    incomplete: bool = False

    @property
    def failed(self):
        # A normal negative result (e.g. grep with no matches) still has complete output.
        return self.error is not None or self.incomplete


@dataclass(frozen=True)
class Stage:
    command: list[str] | Noclobber | For | If
    source: str | bytes | None = None
    stderr: Stderr = None
    drains_stdin: bool = False


def _lookup_failure(exc):
    return isinstance(exc, FileSystemError) and exc.code in {"not_found", "not_directory", "is_directory"}


class LoopControl(Exception):
    def __init__(self, kind):
        self.kind = kind


class SubstitutionFailure(Exception):
    """Return an incomplete substitution to the enclosing command's && / || chain."""

    def __init__(self, status: Status):
        self.status = status


@dataclass(frozen=True)
class Executor:
    fs: "FileSystem"
    parser: Parser
    registry: CommandRegistry
    require_complete: bool = False

    def for_writer(self):
        # Propagate the output requirement through nested blocks and substitutions.
        return self if self.require_complete else replace(self, require_complete=True)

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
            # xargs must also recheck its target under the current guest's grants.
            if command.name != "xargs":
                return command, plan
        else:
            command = self.registry.parse(argv[0], argv[1:], call.scope)
            plan = None if command.help_requested else command.spec.prepare(command)
        if command.name == "python" and not command.help_requested:
            code = command.options["c"]
            if DYNAMIC in code:
                raise syntax("Python code must be static")
            self.fs._python_runner.check_code(code, call)
        if plan is not None:
            for config in plan.configurations():
                programs = (config.get("program", ""), config.get("format", ""), *config.get("scripts", ()))
                if any(DYNAMIC in program for program in programs):
                    raise syntax("programs and format strings must be static")
                await self.fs.engine.validate(plan.kind, config, call)
        elif command.name == "xargs" and not command.help_requested:
            target = xargs.argv(command, [DYNAMIC], call.limits)
            if DYNAMIC in target[0]:
                raise syntax("xargs target must be static")
            await self.validate_argv(target, call, depth=depth + 1)
        call.command_plans[key] = command, plan
        return command, plan

    @staticmethod
    def allows_stdin(command, plan):
        return plan is not None or command.name in {"cat", "rg", "grep", "od"}

    async def prepare(self, request, call):
        if len(request.cmd.encode()) > call.limits.max_cmd_bytes:
            raise FileSystemError("limit_exceeded", "max_cmd_bytes exceeded")
        program = self.parser.parse(request.cmd, max_depth=call.limits.max_loop_depth)
        await Preflight(self, call).program(program, {"?": DYNAMIC})
        return program

    async def resolve(self, word, call, variables):
        """Run each substitution once, keeping its stdout a single literal part."""
        if all(part.program is None for part in word.parts):
            return word, Status()
        parts = []
        status = Status()
        remaining = call.limits.max_cmd_bytes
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
            if self.require_complete and status.failed:
                raise SubstitutionFailure(status)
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

    async def run_command(self, argv, stdin, call):
        """Treat every argument as a single quoted word. Never parse guest data as shell source."""
        if any("\0" in arg for arg in argv):
            raise syntax("command arguments cannot contain NUL")
        if sum(len(arg.encode()) for arg in argv) + len(argv) - 1 > call.limits.max_cmd_bytes:
            raise FileSystemError("limit_exceeded", "max_cmd_bytes exceeded")
        command = Command(tuple(Word((Part(arg),)) for arg in argv), input=stdin)
        program = ((";", Pipeline((command,))),)
        await Preflight(self, call).program(program, {"?": DYNAMIC})
        # A Python caller can pass the returned text straight to a writer.
        return await self.for_writer().run(program, call)

    async def run(self, program, call):
        invocation = call.invocation
        status = await self.program(program, call, invocation.output, {"?": "0"})
        if self.require_complete and status.incomplete:
            error = FileSystemError("command_failed", "Incomplete command output").as_dict()
            return invocation.result(status.code, error)
        return invocation.result(status.code, status.error)

    async def program(self, program, call, emit, variables):
        status = Status()
        for connector, node in program:
            call.check()
            # Allow an explicit || fallback before abandoning a partial redirect.
            if self.require_complete and connector == ";" and status.failed:
                return status
            if connector == "&&" and status.code != 0 or connector == "||" and status.code == 0:
                continue
            try:
                if isinstance(node, Assignment):
                    call.consume("max_commands")
                    value, status = await self.resolve(node.value, call, variables)
                    limit = call.limits.max_cmd_bytes
                    assign(variables, node.name, value.expand(variables, limit)[0], limit)
                elif isinstance(node, Control):
                    raise LoopControl(node.kind)
                elif isinstance(node, Pipeline):
                    executor = self.for_writer() if node.commands[-1].output is not None else self
                    status = await executor.pipeline(node, call, emit, variables)
                else:
                    status = await self.block(node, call, emit, variables)
            except SubstitutionFailure as failure:
                status = failure.status
            variables["?"] = str(status.code)
        return status

    async def block(self, node, call, emit, variables):
        async def run(program):
            return await self.program(program, call, emit, variables)

        if isinstance(node, If):
            for condition, body in node.branches:
                status = await run(condition)
                if self.require_complete and status.failed:
                    return status
                if status.code == 0:
                    return await run(body)
            return await run(node.otherwise)

        words = [(await self.resolve(word, call, variables))[0] for word in node.values]
        values = await self.expand(words, call, variables)
        status = Status()
        previous = variables.get(node.name)
        try:
            for value in values:
                call.consume("max_loop_iterations")
                variables[node.name] = value
                try:
                    status = await run(node.body)
                    if self.require_complete and status.failed:
                        return status
                except LoopControl as signal:
                    status = Status()
                    variables["?"] = "0"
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
            if argv[index] == "-" and self.allows_stdin(command, plan):
                continue
            path = RemePath.parse(argv[index])
            if command.writes_path(index):
                call.scope.require(path, write=True)
            if command.name not in PER_OPERAND and argv[index].endswith("/"):
                await check_trailing_slash(ScopedFileOps(call), path, command, index)
        if has_input and command.name == "rg" and not plan.paths and "files" not in command.options:
            # A cached plan is shared across invocations with different input sources.
            plan = replace(plan, paths=("-",))
        return await command.spec.execute(command, call, stdin, emit, plan)

    async def redirection(self, word, call, variables, *, write=False):
        resolved, _ = await self.resolve(word, call, variables)
        paths = await self.expand((resolved,), call, variables, (0,))
        if len(paths) != 1:
            raise syntax("ambiguous redirection")
        path = call.scope.require(paths[0], write=write)
        if paths[0].endswith("/"):
            await check_trailing_slash(ScopedFileOps(call), path)
        return paths[0]

    async def stage(self, command, call, variables):
        if not isinstance(command, Command):
            return Stage(command, stderr=command.stderr)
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
        source = None
        if isinstance(command.input, bytes):
            source = command.input
        elif isinstance(command.input, HereDocument):
            body, _ = await self.resolve(command.input.body, call, variables)
            source = body.expand(variables, call.limits.max_cmd_bytes)[0].encode()
        elif command.input is not None:
            source = await self.redirection(command.input, call, variables)
        # Only propagate full consumption through filters known to drain stdin.
        drains = (
            plan is not None
            and parsed.name in ("grep", "rg", "sort")
            and not plan.paths
            and not parsed.options.keys() & {"q", "l", "m", "files"}
            and argv == raw
        )
        return Stage(argv, source, command.stderr, drains)

    async def pipeline(self, node: Pipeline, call, emit, variables):
        # Determine which substitutions must succeed before expanding any stage.
        stages = []
        for command in node.commands:
            if isinstance(command, Command):
                name = command.words[0].text
                kind = call.invocation.command_kinds[command]
            else:
                name = "set" if isinstance(command, Noclobber) else "for" if isinstance(command, For) else "if"
                kind = "control"
            stages.append({"command": name, "op_kind": kind, "exit_code": None, "early_closed": False})
        last_writer = max((i for i, stage in enumerate(stages) if stage["op_kind"] != "read"), default=-1)
        if self.require_complete:
            # A surrounding block may be staging this pipeline's output.
            last_writer = len(node.commands)
        commands = []
        for index, command in enumerate(node.commands):
            executor = self.for_writer() if index <= last_writer else self
            commands.append(await executor.stage(command, call, variables))
        output = node.commands[-1].output

        async def noclobber_error(exc):
            # Only redirections preceding > are active when opening the target fails.
            stderr = commands[-1].stderr
            message = (exc.message + "\n").encode()
            if stderr == "original":
                await emit(message)
            elif stderr != "discard":
                await call.write_stderr(message)
            error = exc.as_dict()
            stages[-1].update(exit_code=1, error=error)
            return Status(1, error)

        if output is not None:
            operator, word = output
            target = await self.redirection(word, call, variables, write=True)
            mode = "append" if operator == ">>" else "replace"
            if operator == ">" and variables.get("-") == "C":
                mode = "create"
                if await ScopedFileOps(call).exists(target):
                    call.consume("max_commands")
                    call.invocation.stages.append(stages[-1])
                    exc = FileSystemError("already_exists", f"cannot overwrite existing file: {target}")
                    return await noclobber_error(exc)
        pipes = []
        consume_all = consumes_all(emit)
        for stage in reversed(commands[1:]):
            consume_all = consume_all and stage.drains_stdin
            pipes.append(Pipe(call, consume_all=consume_all))
        pipes.reverse()
        statuses = [Status()] * len(commands)
        call.invocation.stages.extend(stages)
        failure = None
        control = None
        staged = bytearray()
        workers = []

        async def redirect_output(data):
            if len(staged) + len(data) > call.limits.max_redirect_bytes:
                raise FileSystemError("limit_exceeded", "max_redirect_bytes exceeded")
            staged.extend(data)

        async def execute(index):
            nonlocal failure, control
            stage = commands[index]
            source = stage.source
            if index:
                stdin = pipes[index - 1]
            elif isinstance(source, str):
                stdin = ScopedFileOps(call).read_bytes(source)
            else:
                stdin = bytes_source(source or b"")
            original = pipes[index] if index < len(pipes) else emit
            writer = redirect_output if output is not None and index == len(pipes) else original

            async def emit_until_closed(data):
                # A downstream head can stop reading before awk reports its exit status.
                if not stages[index]["early_closed"]:
                    try:
                        await writer(data)
                    except EarlyClose:
                        stages[index]["early_closed"] = True

            if stage.stderr in ("discard", "discard_after_output"):
                call.redirect_stderr(None)
            elif stage.stderr:
                call.redirect_stderr(writer if stage.stderr == "stdout" else original)
            try:
                if isinstance(stage.command, list):
                    is_awk = stage.command[0] == "awk"
                    sink = emit_until_closed if is_awk and index < last_writer else writer
                    code = await self.run_argv(
                        stage.command, call, stdin, sink, has_input=index > 0 or source is not None
                    )
                    # awk is read-only, but an explicit exit can leave partial output.
                    incomplete = bool(code) and (is_awk or stages[index]["op_kind"] == "composite")
                    statuses[index] = Status(code, incomplete=incomplete)
                else:
                    # Only a pipe isolates assignments. A redirected block stays in the current scope.
                    scope = variables.copy() if pipes else variables
                    executor = self.for_writer() if index < last_writer else self
                    if isinstance(stage.command, Noclobber):
                        call.consume("max_commands")
                        scope["-"] = "C" if stage.command.enabled else ""
                    else:
                        statuses[index] = await executor.block(stage.command, call, writer, scope)
                stages[index]["exit_code"] = statuses[index].code
            except OperandFailure as exc:
                statuses[index] = Status(exc.status, exc.error)
                stages[index].update(exit_code=exc.status, error=exc.error)
            except SubstitutionFailure as exc:
                statuses[index] = exc.status
                stages[index]["exit_code"] = exc.status.code
            except LoopControl as signal:
                # Only a standalone redirected block can control the enclosing loop.
                if not pipes:
                    control = signal
                stages[index]["exit_code"] = 0
            except EarlyClose:
                stages[index].update(exit_code=0, early_closed=True)
                if index == len(pipes):
                    # A downstream reader closed the enclosing compound pipeline.
                    raise
            except FileSystemError as exc:
                stages[index]["exit_code"] = 2
                if not _lookup_failure(exc):
                    raise
                statuses[index] = Status(2, exc.as_dict())
                stages[index]["error"] = statuses[index].error
                try:
                    await call.write_stderr((exc.message + "\n").encode())
                except EarlyClose:
                    stages[index]["early_closed"] = True
                    if index == len(pipes):
                        raise
            finally:
                # Stop siblings before closing a failed input. A writer such as tee
                # must not see a normal EOF and publish incomplete data.
                status = statuses[index]
                if (status.error and last_writer >= 0) or (status.incomplete and index < last_writer):
                    failure = status
                    for worker in workers:
                        if worker is not asyncio.current_task():
                            worker.cancel()
                if stages[index]["exit_code"] is None:
                    stages[index]["exit_code"] = 130
                await close_source(stdin)
            # On cancellation or a fatal error, TaskGroup stops the readers instead.
            if index < len(pipes):
                # After an early close, upstream may still be reporting a failed operand.
                # A later tee must only see EOF once those stages have succeeded.
                if index and index < last_writer:
                    await asyncio.wait(workers[:index])
                try:
                    await pipes[index].finish()
                except EarlyClose:
                    stages[index]["early_closed"] = True

        if len(commands) == 1:
            # A handled command error must not cancel the parent Python invocation.
            await asyncio.create_task(execute(0))
        else:
            try:
                async with asyncio.TaskGroup() as tasks:
                    for index in range(len(commands)):
                        workers.append(tasks.create_task(execute(index)))
            except ExceptionGroup as group:
                raise group.exceptions[0] from group
            finally:
                for pipe in pipes:
                    await pipe.aclose()
        if failure is not None:
            return failure
        if output is not None:
            try:
                await self.fs.operations.write_bytes(target, bytes(staged), call, mode=mode)
            except FileSystemError as exc:
                if mode != "create" or exc.code != "already_exists":
                    raise
                return await noclobber_error(exc)
        if control is not None:
            raise control
        return statuses[-1]
