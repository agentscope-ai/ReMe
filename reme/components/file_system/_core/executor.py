"""Static preflight and request-owned execution of the restricted shell AST."""

import asyncio

from ....schema.file_system import FileSystemError
from .commands import compute, files as file_commands, utilities
from .commands.native import NativePlan, native_plan
from .context import logical_path
from .engine import close_source
from .files import ScopedFileOps
from .lexer import syntax
from .parser import Control, For, Pipeline
from .search import search_plan
from .streams import EarlyClose, OutputCollector, Pipe
from .text import bytes_source

DYNAMIC = "__reme_loop_value__"
FILE_COMMANDS = frozenset("ls find stat tree mkdir rmdir touch cp mv rm du write edit".split())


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
            file_commands.validate(command)
            utilities.validate(command)
            plan = native_plan(command)
            if command.name in ("rg", "grep"):
                configuration, paths = search_plan(command)
                plan = NativePlan("search", configuration, tuple(paths))
        if plan is not None:
            for field in ("program", "scripts", "format"):
                if DYNAMIC in str(plan.configuration.get(field, "")):
                    raise syntax("programs and format strings must be static")
            await self.fs.engine.validate(plan.kind, plan.configuration, call)
        elif command.name == "xargs":
            target = command.operands or ("echo",)
            if DYNAMIC in target[0]:
                raise syntax("xargs target must be static")
            await self.validate_argv([*target, "__reme_item__"], call, depth=depth + 1)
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
                for index, command in enumerate(node.commands):
                    if command.words[0].dynamic:
                        raise syntax("command names must be static")
                    argv = [word.expand(variables)[0] for word in command.words]
                    if any(
                        word.dynamic and value.startswith("-") and not word.static_option
                        for word, value in zip(command.words, argv)
                    ):
                        raise syntax("option names must be static")
                    parsed, _ = await self.validate_argv(argv, call)
                    if parsed.name == "write" and "content" in parsed.options and (index or command.input is not None):
                        raise syntax("write takes either --content or stdin")
                    if command.input is not None:
                        logical_path(command.input.expand(variables)[0])
                    if command.output is not None:
                        logical_path(command.output[1].expand(variables)[0])

    async def expand(self, words, call):
        argv, after_options = [], False
        for word in words:
            value, pattern, glob = word.expand(call.variables)
            if word.dynamic and value.startswith("-") and not after_options and not word.static_option:
                raise syntax("dynamic values beginning with '-' require --")
            if value == "--":
                after_options = True
            if glob and value != "[":
                try:
                    matches = await ScopedFileOps(call).glob(pattern)
                except FileSystemError as exc:
                    if exc.code != "not_found":
                        raise
                    matches = []
                argv.extend(matches or [value])
            else:
                argv.append(value)
        return argv

    async def run(self, request, call):
        output = call.stdout = OutputCollector(call.limits.max_output_bytes)
        if len(request.cmd.encode()) > call.limits.max_cmd_bytes:
            raise FileSystemError("limit_exceeded", "max_cmd_bytes exceeded")
        program = self.parser.parse(request.cmd)
        await self.preflight(program, call)
        status = await self.program(program, call, output.write)
        return status, output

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
        if command.name in FILE_COMMANDS:
            return await file_commands.execute(command, call, stdin, emit)
        if command.name == "cat":
            return await compute.cat(command, call, stdin, emit)
        if command.name in ("rg", "grep"):
            return await compute.search(command, call, stdin, emit, plan)
        if plan is not None:
            return await compute.execute(command, call, stdin, emit, plan)
        return await utilities.execute(command, call, stdin, emit)

    async def pipeline(self, node: Pipeline, call, emit):
        commands = []
        for command in node.commands:
            argv = await self.expand(command.words, call)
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
        stages = [{"command": argv[0], "exit_code": None, "early_closed": False} for argv, _, _ in commands]
        call.stages.extend(stages)
        staged = bytearray()
        error = None

        async def stage(index):
            nonlocal error
            argv, source, target = commands[index]
            stdin = (
                pipes[index - 1] if index else ScopedFileOps(call).read_bytes(source) if source else bytes_source(b"")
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
