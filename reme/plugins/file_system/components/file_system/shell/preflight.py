"""Check the whole program, including nested and inactive branches, without running it."""

from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError

from .parser import Assignment, Control, For, If, Noclobber, Pipeline
from .paths import RemePathPattern
from .words import DYNAMIC, HereDocument, Word, assign, syntax


class Preflight:
    def __init__(self, executor, call):
        self.executor = executor
        self.call = call
        self.limit = call.limits.max_cmd_bytes

    async def word(self, word, variables, depth):
        for part in word.parts:
            if part.program is not None:
                await self.program(part.program, variables.copy(), depth=depth + 1)
        return word.expand(variables, self.limit)[0]

    def path(self, word, variables, *, write=False):
        for variant in word.variants(self.call.limits):
            value, pattern, glob = variant.expand(variables, self.limit)
            if variant.dynamic and DYNAMIC in value:
                # A substitution may itself write files. Check every complete
                # directory known before it, even when the final name is unknown.
                prefix = pattern.partition(DYNAMIC)[0]
                if prefix.startswith("remefs://"):
                    directory = prefix[: prefix.rfind("/") + 1]
                    root = RemePathPattern.parse(directory).root
                    self.call.scope.require(root, navigation=True, write=write)
                continue
            root = RemePathPattern.parse(pattern).root if glob else RemePath.parse(value)
            self.call.scope.require(root, navigation=glob or not write, write=write)

    async def command(self, command, variables, depth):
        if command.words[0].dynamic:
            raise syntax("command names must be static")
        argv = []
        after_options = False
        remaining = self.limit
        for word in command.words:
            value = await self.word(word, variables, depth)
            word.check_option(value, after_options)
            after_options |= value == "--"
            remaining -= len(value.encode())
            if remaining < 0:
                raise FileSystemError("limit_exceeded", "expanded arguments exceed max_cmd_bytes")
            argv.append(value)
        parsed, plan = await self.executor.validate_argv(argv, self.call)
        # Command names and option flags are static, including sed's in-place flag.
        self.call.invocation.command_kinds[command] = parsed.op_kind
        for index in parsed.path_positions(plan):
            if argv[index] == "-" and self.executor.allows_stdin(parsed, plan):
                continue
            self.path(command.words[index], variables, write=parsed.writes_path(index))
        if isinstance(command.input, HereDocument):
            await self.word(command.input.body, variables, depth)
        elif isinstance(command.input, Word):
            await self.word(command.input, variables, depth)
            self.path(command.input, variables)

    async def program(self, program, variables, *, loops=0, depth=0):
        if depth > 32:
            raise syntax("shell block nesting limit exceeded")
        for connector, node in program:
            if isinstance(node, Assignment):
                value = await self.word(node.value, variables, depth)
                assign(variables, node.name, value if connector == ";" else DYNAMIC, self.limit)
            elif isinstance(node, Control):
                if not loops:
                    raise syntax("loop control requires an enclosing for loop")
            elif isinstance(node, Pipeline):
                if len(node.commands) > self.call.limits.max_pipeline_stages:
                    raise syntax("too many pipeline stages")
                for command in node.commands:
                    if command.output is not None:
                        _, target = command.output
                        await self.word(target, variables, depth)
                        self.path(target, variables, write=True)
                    if isinstance(command, Noclobber):
                        continue
                    if isinstance(command, (For, If)):
                        scope = variables.copy() if len(node.commands) > 1 else variables
                        await self.block(command, scope, loops, depth)
                    else:
                        await self.command(command, variables, depth)
            else:
                await self.block(node, variables, loops, depth)

    async def block(self, node, variables, loops, depth):
        # A branch may not run, and a loop may run zero or many times.
        possible = set()
        if isinstance(node, For):
            if not self.call.fs.config.enable_for or loops >= self.call.limits.max_loop_depth:
                raise syntax("for loops are disabled or too deeply nested")
            for word in node.values:
                await self.word(word, variables, depth)
            local = {**variables, node.name: DYNAMIC}
            await self.program(node.body, local, loops=loops + 1, depth=depth + 1)
            possible.update(name for name in local if name != node.name and local[name] != variables.get(name))
        else:
            local = variables.copy()
            for condition, body in node.branches:
                await self.program(condition, local, loops=loops, depth=depth + 1)
                branch = local.copy()
                await self.program(body, branch, loops=loops, depth=depth + 1)
                possible.update(name for name in branch if branch[name] != variables.get(name))
            await self.program(node.otherwise, local, loops=loops, depth=depth + 1)
            possible.update(name for name in local if local[name] != variables.get(name))
        variables.update(dict.fromkeys(possible, DYNAMIC))
