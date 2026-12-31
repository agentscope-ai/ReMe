"""Explicit command specifications, argument validation, and authorization."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.schema.shell import command_name

from . import commands, compare, compute, listing, xargs
from .parser import argument_error, integer


@dataclass(frozen=True)
class Spec:
    op_kind: str
    native: str | None = None
    prepare: Callable = commands.validate
    execute: Callable = commands.execute
    paths: Literal["none", "all", "first", "test"] = "none"
    flags: str = ""
    values: str = ""
    long_flags: tuple[str, ...] = ()
    long_values: tuple[str, ...] = ()
    repeated: tuple[str, ...] = ()
    last_wins: tuple[str, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()
    minimum: int = 0
    maximum: int | None = None
    numeric_operands: bool = False
    stop_at_operand: bool = False
    fail_on_nonzero: bool = False

    def parse(self, name, argv, positions=None):
        options, operands, index, positional = {}, [], 0, False
        positions = list(range(1, len(argv) + 1)) if positions is None else positions
        operand_positions = []
        aliases = dict(self.aliases)

        def option(key, value=True):
            key = aliases.get(key, key)
            if key in self.last_wins:
                for mode in self.last_wins:
                    options.pop(mode, None)
            if key in self.repeated:
                options.setdefault(key, []).append(value)
            else:
                options[key] = value

        while index < len(argv):
            word = argv[index]
            index += 1
            # echo treats everything after the leading -n flags as text, including Markdown separators.
            if not positional and name == "echo" and word != "--" and not re.fullmatch(r"-n+", word):
                positional = True
            if not positional and word == "--":
                positional = True
            elif not positional and word.startswith("--"):
                key, separator, value = word[2:].partition("=")
                if key in self.long_values:
                    if not separator:
                        if index == len(argv):
                            raise argument_error(f"--{key} needs a value")
                        value, index = argv[index], index + 1
                    option(key, value)
                elif key in self.long_flags and not separator:
                    option(key)
                else:
                    raise argument_error(f"unsupported option for {name}: --{key}")
            elif (
                not positional
                and word.startswith("-")
                and word != "-"
                and not (self.numeric_operands and word[1:].isdigit())
            ):
                offset = 1
                while offset < len(word):
                    key = word[offset]
                    offset += 1
                    if key in self.flags:
                        option(key)
                    elif key in self.values:
                        value = word[offset:]
                        if not value:
                            if index == len(argv):
                                raise argument_error(f"-{key} needs a value")
                            value, index = argv[index], index + 1
                        option(key, value)
                        break
                    else:
                        raise argument_error(f"unsupported option for {name}: -{key}")
            else:
                operands.append(word)
                operand_positions.append(positions[index - 1])
                if self.stop_at_operand:
                    positional = True
        if len(operands) < self.minimum or self.maximum is not None and len(operands) > self.maximum:
            raise argument_error(f"wrong number of operands for {name}")
        return ParsedCommand(name, tuple(operands), options, tuple(operand_positions))


@dataclass(frozen=True)
class ParsedCommand:
    name: str
    operands: tuple[str, ...]
    options: dict = field(default_factory=dict)
    operand_positions: tuple[int, ...] = ()
    help_requested: bool = False

    @property
    def spec(self):
        return SPECS[self.name]

    @property
    def in_place(self):
        return self.name == "sed" and "i" in self.options

    @property
    def op_kind(self):
        if self.help_requested or self.name == "tee" and not self.operands:
            return "read"
        return "content" if self.in_place else self.spec.op_kind

    def writes_path(self, position):
        """cp reads its sources. mv also removes them."""
        if self.name == "cp":
            return position == self.operand_positions[-1]
        return self.in_place or self.name == "tee" or self.name in WRITE_COMMANDS

    def path_positions(self, plan):
        """Preflight, glob expansion and execution consume exactly the same roles."""
        if self.help_requested:
            return ()
        if plan is not None:
            count = len(plan.paths)
            return self.operand_positions[-count:] if count else ()
        if self.spec.paths == "all":
            return self.operand_positions
        if self.spec.paths == "first":
            return self.operand_positions[:1]
        if self.spec.paths == "test" and len(self.operands) == 2 and self.operands[0] in FILE_TESTS:
            return self.operand_positions[1:]
        return ()


def _native(operation, **options):
    return Spec("read", native=operation, prepare=compute.native_plan, execute=compute.execute, **options)


def _search(**options):
    return Spec("read", native="search", prepare=compute.search_plan, execute=compute.search, **options)


SPECS = MappingProxyType(
    {
        "ls": Spec("read", paths="all", flags="aldth1psi", values="T", execute=listing.list_entries),
        "find": Spec(
            "read",
            paths="all",
            long_flags=("print0",),
            long_values=("type", "name", "iname", "maxdepth", "mmin"),
            execute=listing.find,
        ),
        "stat": Spec(
            "read",
            paths="all",
            values="c",
            long_values=("format",),
            aliases=(("format", "c"),),
            minimum=1,
            prepare=listing.validate_stat,
            execute=listing.stat_entries,
        ),
        "tree": Spec("read", paths="all", flags="a", values="L"),
        "mkdir": Spec("directory", paths="all", flags="p", minimum=1),
        "rmdir": Spec("directory", paths="all", minimum=1),
        "touch": Spec("composite", paths="all", flags="amc", minimum=1),
        "cp": Spec("composite", paths="all", flags="rf", minimum=2),
        "mv": Spec(
            "move",
            paths="all",
            flags="fn",
            long_flags=("force", "no-clobber"),
            long_values=("update",),
            aliases=(("force", "f"), ("no-clobber", "n")),
            last_wins=("f", "n"),
            minimum=2,
        ),
        "rm": Spec("composite", paths="all", flags="rf", minimum=1),
        "du": Spec("read", paths="all", flags="shalb", values="d", long_flags=("apparent-size",)),
        "cat": Spec("read", native="nl", execute=compute.cat, paths="all", flags="nA"),
        "head": _native("head", values="nc"),
        "tail": _native("tail", values="nc"),
        "nl": _native("nl", values="bviws"),
        "diff": Spec(
            "read",
            native="diff",
            prepare=compute.native_plan,
            execute=compare.diff,
            flags="uqr",
            values="x",
            repeated=("x",),
            minimum=2,
            maximum=2,
        ),
        "rg": _search(
            last_wins=("l", "c", "files"),
            flags="niFlvcq0oIx",
            values="eCgAmB",
            long_flags=(
                "files",
                "hidden",
                "no-heading",
                "no-filename",
                "line-regexp",
                "files-with-matches",
                "fixed-strings",
                "count",
                "include-zero",
                "only-matching",
            ),
            long_values=("glob",),
            aliases=(
                ("fixed-strings", "F"),
                ("no-filename", "I"),
                ("line-regexp", "x"),
                ("glob", "g"),
                ("files-with-matches", "l"),
                ("count", "c"),
                ("only-matching", "o"),
            ),
            repeated=("e", "g"),
        ),
        "grep": _search(
            flags="niFlrvcqExho",
            values="eCAmB",
            repeated=("e",),
            long_flags=("fixed-strings", "line-regexp", "no-filename", "only-matching"),
            aliases=(("fixed-strings", "F"), ("line-regexp", "x"), ("no-filename", "h"), ("only-matching", "o")),
        ),
        "sed": _native(
            "sed", flags="nEi", values="e", repeated=("e",), long_flags=("in-place",), aliases=(("in-place", "i"),)
        ),
        "wc": _native("wc", flags="lwc"),
        "sort": _native("sort", flags="nruh", values="kt", repeated=("k",)),
        "python": Spec("composite", execute=commands.run_python, values="c", maximum=0, fail_on_nonzero=True),
        "uniq": _native("uniq", flags="cdu"),
        "cut": _native("cut", flags="s", values="fdc"),
        "tr": _native("tr", flags="dsc", minimum=1, maximum=2),
        "paste": _native("paste", flags="s", values="d"),
        "comm": _native("comm", flags="123", minimum=2, maximum=2),
        "echo": Spec("read", flags="n"),
        "date": Spec("read", flags="u", long_flags=("utc", "universal"), maximum=1),
        "sleep": Spec("read", minimum=1),
        "printf": _native("format", minimum=1, stop_at_operand=True),
        "tee": Spec("content", paths="all", flags="a", long_flags=("append",), aliases=(("append", "a"),)),
        "seq": _native("sequence", values="s", minimum=1, maximum=3, numeric_operands=True),
        "basename": Spec("read", paths="first", minimum=1, maximum=2),
        "dirname": Spec("read", paths="all", minimum=1, maximum=1),
        "jq": _native(
            "jq",
            flags="rcnes",
            long_flags=("slurp",),
            aliases=(("slurp", "s"),),
            long_values=("arg", "argjson"),
            repeated=("arg", "argjson"),
        ),
        "awk": _native("awk", values="Fv", repeated=("v",), minimum=1, fail_on_nonzero=True),
        "base64": _native("base64", flags="d", values="w"),
        "xxd": _native("hex", flags="pr", values="cgls"),
        "md5sum": _native("digest"),
        "sha256sum": _native("digest"),
        "xargs": Spec(
            "composite",
            prepare=xargs.validate,
            execute=xargs.execute,
            flags="0r",
            values="nI",
            stop_at_operand=True,
            fail_on_nonzero=True,
        ),
        "true": Spec("read", stop_at_operand=True),
        "false": Spec("read", stop_at_operand=True),
        "od": Spec("read", paths="all", flags="cv", execute=compute.od),
        "test": Spec("read", paths="test"),
        "[": Spec("read", paths="test"),
    }
)


# "[" is the alternate spelling of test. A sandbox cannot start another sandbox.
WRITE_COMMANDS = frozenset({"mkdir", "rmdir", "touch", "cp", "mv", "rm"})
PYTHON_COMMANDS = frozenset(SPECS) - {"[", "python"}


def validate_commands(names):
    """Validate the same allowlist at the component and Step boundaries."""
    if names is None:
        return
    if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
        raise ValueError("commands must be a list of ReMe Shell command names")
    if unknown := set(map(command_name, names)) - SPECS.keys():
        raise ValueError(f"Unknown commands: {sorted(unknown)}")


FILE_TESTS = {"-e", "-f", "-d", "-s"}


def _parse_test(name, argv):
    """Normalize negation once and retain the original position of any path."""
    end = len(argv)
    if name == "[":
        if not argv or argv[-1] != "]":
            raise argument_error("[ requires a closing ]")
        end -= 1
    start = 1 if end and argv[0] == "--" else 0
    negate = False
    while end - start > 1 and argv[start] == "!":
        if end - start == 3 and argv[start + 1] in commands.COMPARISONS:
            break  # In "! = !" both exclamation marks are literals.
        negate = not negate
        start += 1
    args = tuple(argv[start:end])
    if len(args) == 3 and args[1] in commands.COMPARISONS:
        if args[1].startswith("-"):
            integer(args[0], minimum=None)
            integer(args[2], minimum=None)
    elif len(args) > 1 and not (len(args) == 2 and args[0] in FILE_TESTS | {"-n", "-z"}):
        raise argument_error("unsupported test expression")
    return ParsedCommand(name, args, {"negate": negate}, tuple(range(start + 1, end + 1)))


def parse_command(name, argv):
    name = command_name(name)
    positions = list(range(1, len(argv) + 1))
    if name not in SPECS:
        raise argument_error(f"unknown command: {name}")
    if len(argv) == 1 and argv[0] == "--help":
        return ParsedCommand(name, (), help_requested=True)
    if name in ("head", "tail") and argv and re.fullmatch(r"-[0-9]+", argv[0]):
        argv = ["-n" + argv[0][1:], *argv[1:]]
    if name == "find":
        if argv and argv[0] == "--":
            argv, positions = argv[1:], positions[1:]
        roots, options = listing.parse_find(argv, SPECS[name])
        return ParsedCommand(name, tuple(roots), options, tuple(positions[: len(roots)]))
    # test's unary and numeric operators are operands, not command options.
    if name in ("test", "["):
        return _parse_test(name, argv)
    # --arg/--argjson take a variable name and a value.
    if name == "jq":
        converted, converted_positions, index, ended = [], [], 0, False
        while index < len(argv):
            if not ended and argv[index] in ("--arg", "--argjson"):
                if index + 2 >= len(argv):
                    raise argument_error("jq variable requires a name and value")
                converted.extend((argv[index], argv[index + 1] + "=" + argv[index + 2]))
                converted_positions.extend((positions[index], positions[index + 2]))
                index += 3
            else:
                converted.append(argv[index])
                converted_positions.append(positions[index])
                ended |= argv[index] == "--"
                index += 1
        argv, positions = converted, converted_positions
    return SPECS[name].parse(name, argv, positions)


def help_text(name, *, writable):
    from .help import command_help

    name = command_name(name)
    return command_help(name, SPECS[name], writable=writable)


class CommandRegistry:
    @property
    def native_operations(self):
        return {spec.native for spec in self.commands.values() if spec.native}

    def __init__(self, commands=None):
        validate_commands(commands)
        allowed = SPECS if commands is None else map(command_name, commands)
        self.commands = MappingProxyType({name: SPECS[name] for name in allowed})

    def require(self, name, scope):
        name = command_name(name)
        if name not in self.commands or scope.commands is not None and name not in scope.commands:
            raise FileSystemError("permission_denied", f"command is not allowed: {name}")
        if name == "python":
            scope.require_python()
        if not scope.write_paths and name in WRITE_COMMANDS:
            raise FileSystemError("permission_denied", f"command requires write access: {name}")

    def parse(self, name, argv, scope):
        self.require(name, scope)
        try:
            command = parse_command(name, argv)
            if command.name == "tee" and command.operands and not scope.write_paths:
                raise FileSystemError("permission_denied", "command requires write access: tee")
            return command
        except FileSystemError as exc:
            if exc.code != "invalid_arguments":
                raise
            message = f"{exc.message}. Try '{name} --help'."
            raise FileSystemError("invalid_arguments", message, exit_code=1 if name == "find" else 2) from exc
