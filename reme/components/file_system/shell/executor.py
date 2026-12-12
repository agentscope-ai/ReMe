"""Static preflight and invocation-owned execution of shell programs."""

import asyncio
import time

from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError
from ....schema.shell import ShellResult
from ..runtime.engine import (
    EarlyClose,
    OutputCollector,
    Pipe,
    bytes_source,
    close_source,
)
from ..runtime.files import ScopedFileOps
from .parser import Control, For, Pipeline, RemePathPattern, expand_pattern, syntax

DYNAMIC = "__reme_loop_value__"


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
            plan = command.spec.prepare(command)
        if plan is not None:
            for field in ("program", "scripts", "format"):
                if DYNAMIC in str(plan.configuration.get(field, "")):
                    raise syntax("programs and format strings must be static")
            await self.fs.engine.validate(plan.kind, plan.configuration, call)
        elif command.name == "xargs":
            target = command.operands or ("echo",)
            if DYNAMIC in target[0]:
                raise syntax("xargs target must be static")
            await self.validate_argv([*target, DYNAMIC], call, depth=depth + 1)
        call.command_plans[key] = command, plan
        return command, plan

    async def preflight(self, program, call, variables=None, depth=0):
        variables = variables or {}
        for _, node in program:
            if isinstance(node, For):
                if not self.fs.shell_config.enable_for or depth >= call.limits.max_loop_depth:
                    raise syntax("for loops are disabled or too deeply nested")
                for word in node.values:
                    word.expand(variables)
                await self.preflight(node.body, call, {**variables, node.name: DYNAMIC}, depth + 1)
            elif isinstance(node, Control):
                if not depth:
                    raise syntax("loop control requires an enclosing for loop")
            else:
                if len(node.commands) > call.limits.max_pipeline_stages:
                    raise syntax("too many pipeline stages")
                for command in node.commands:
                    if command.words[0].dynamic:
                        raise syntax("command names must be static")
                    argv = [word.expand(variables)[0] for word in command.words]
                    if any(
                        word.dynamic and value.startswith("-") and not word.static_option
                        for word, value in zip(command.words, argv)
                    ):
                        raise syntax("option names must be static")
                    parsed, plan = await self.validate_argv(argv, call)
                    self.check_paths(argv, parsed, plan, words=command.words)
                    if command.input is not None:
                        self.check_path_word(command.input, variables)
                    if command.output is not None:
                        self.check_path_word(command.output[1], variables)

    @staticmethod
    def check_path_word(word, variables):
        value, pattern, glob = word.expand(variables)
        if not word.dynamic:
            RemePathPattern.parse(pattern) if glob else RemePath.parse(value)

    @staticmethod
    def check_paths(argv, command, plan, *, words=None):
        for index in command.path_positions(plan):
            value = argv[index]
            if words is not None and words[index].dynamic:
                continue
            if value == "-" and (plan is not None or command.name in {"cat", "rg", "grep"}):
                continue
            if words is not None and any(
                part.glob and any(char in part.text for char in "*?[") for part in words[index].parts
            ):
                RemePathPattern.parse(value)
            else:
                RemePath.parse(value)

    async def expand(self, words, call, positions=None):
        argv, after_options = [], False
        for index, word in enumerate(words):
            value, pattern, glob = word.expand(call.variables)
            if word.dynamic and value.startswith("-") and not after_options and not word.static_option:
                raise syntax("dynamic values beginning with '-' require --")
            if value == "--":
                after_options = True
            if (
                glob
                and value != "["
                and (index in positions if positions is not None else value.startswith("remefs://"))
            ):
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

    async def prepare(self, request, call):
        if len(request.cmd.encode()) > call.limits.max_cmd_bytes:
            raise FileSystemError("limit_exceeded", "max_cmd_bytes exceeded")
        program = self.parser.parse(request.cmd)
        await self.preflight(program, call)
        return program

    async def run(self, program, call, *, capture=True):
        started = time.monotonic()
        first_stage = len(call.stages)
        output = OutputCollector(call.limits.max_output_bytes)
        if capture:
            call.stdout = output
            call.stderr = OutputCollector(call.limits.max_output_bytes)
        status = await self.program(program, call, output.write)
        return ShellResult(
            exit_code=status,
            images=call.images,
            stdout=output.text(),
            stderr=call.stderr.text() if call.stderr else "",
            truncated=output.truncated,
            changed_paths=list(call.changed_paths),
            stages=call.stages[first_stage:],
            duration_ms=(time.monotonic() - started) * 1000,
        )

    async def program(self, program, call, emit):
        status = 0
        for connector, node in program:
            call.check()
            if connector == "&&" and status != 0 or connector == "||" and status == 0:
                continue
            if isinstance(node, For):
                values = await self.expand(node.values, call)
                status = 0
                previous = call.variables.get(node.name)
                defined = node.name in call.variables
                try:
                    for value in values:
                        call.consume("max_loop_iterations")
                        call.variables[node.name] = value
                        try:
                            status = await self.program(node.body, call, emit)
                        except LoopControl as signal:
                            status = 0
                            if signal.kind == "break":
                                break
                finally:
                    if defined:
                        call.variables[node.name] = previous
                    else:
                        call.variables.pop(node.name, None)
            elif isinstance(node, Control):
                raise LoopControl(node.kind)
            else:
                status = await self.pipeline(node, call, emit)
        return status

    async def run_argv(self, argv, call, stdin, emit):
        call.consume("max_commands")
        command, plan = await self.validate_argv(argv, call)
        self.check_paths(argv, command, plan)
        return await command.spec.execute(command, call, stdin, emit, plan)

    async def pipeline(self, node: Pipeline, call, emit):
        commands = []
        for command in node.commands:
            raw = [word.expand(call.variables)[0] for word in command.words]
            parsed, plan = await self.validate_argv(raw, call)
            argv = await self.expand(command.words, call, parsed.path_positions(plan))
            inputs = await self.expand((command.input,), call) if command.input else []
            if len(inputs) > 1:
                raise syntax("ambiguous input redirection")
            source = inputs[0] if inputs else None
            target = None
            if command.output:
                paths = await self.expand((command.output[1],), call)
                if len(paths) != 1:
                    raise syntax("ambiguous output redirection")
                target = command.output[0], paths[0]
                call.scope.require(paths[0], write=True)
            commands.append((argv, source, target))
        pipes = [Pipe(call) for _ in commands[1:]]
        statuses = [0] * len(commands)
        stages = [
            {
                "command": argv[0],
                "op_kind": self.registry.commands[argv[0]].op_kind,
                "exit_code": None,
                "early_closed": False,
            }
            for argv, _, _ in commands
        ]
        call.stages.extend(stages)
        staged = bytearray()
        error = None

        async def stage(index):
            nonlocal error
            argv, source, target = commands[index]
            stdin = (
                pipes[index - 1] if index else (ScopedFileOps(call).read_bytes(source) if source else bytes_source(b""))
            )

            async def redirect_output(data):
                if len(staged) + len(data) > call.limits.max_redirect_bytes:
                    raise FileSystemError("limit_exceeded", "max_redirect_bytes exceeded")
                staged.extend(data)

            writer = redirect_output if target is not None else pipes[index].write if index < len(pipes) else emit

            try:
                statuses[index] = await self.run_argv(argv, call, stdin, writer)
                stages[index]["exit_code"] = statuses[index]
            except EarlyClose:
                stages[index].update(exit_code=0, early_closed=True)
            except Exception as exc:
                stages[index]["exit_code"] = 2
                error = exc
                raise
            finally:
                if stages[index]["exit_code"] is None:
                    stages[index]["exit_code"] = 130
                await close_source(stdin)
                if index < len(pipes):
                    await pipes[index].finish()

        try:
            async with asyncio.TaskGroup() as tasks:
                for index in range(len(commands)):
                    tasks.create_task(stage(index))
        except ExceptionGroup:
            if error is not None:
                raise error
            raise
        finally:
            for pipe in pipes:
                await pipe.aclose()
        if commands[-1][2] is not None:
            operator, target = commands[-1][2]
            if operator == ">>":
                await self.fs.operations.append_bytes(target, bytes(staged), call)
            else:
                await ScopedFileOps(call).write_bytes(target, bytes(staged))
        return statuses[-1]
