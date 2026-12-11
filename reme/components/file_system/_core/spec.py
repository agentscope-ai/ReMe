"""Strict argv parsing shared by static preflight and actual dispatch."""

from dataclasses import dataclass, field
from types import MappingProxyType

from ....schema.file_system import FileSystemError


def argument_error(message):
    return FileSystemError("invalid_arguments", message)


def integer(value, *, minimum=0):
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise argument_error(f"expected an integer: {value}") from exc
    if minimum is not None and result < minimum:
        raise argument_error(f"integer must be >= {minimum}")
    return result


@dataclass(frozen=True)
class Spec:
    flags: str = ""
    values: str = ""
    long_flags: tuple[str, ...] = ()
    long_values: tuple[str, ...] = ()
    repeated: tuple[str, ...] = ()
    minimum: int = 0
    maximum: int | None = None
    numeric_operands: bool = False
    stop_at_operand: bool = False

    def parse(self, name, argv):
        options, operands, index, positional = {}, [], 0, False

        def option(key, value=True):
            if key in self.repeated:
                options.setdefault(key, []).append(value)
            else:
                options[key] = value

        while index < len(argv):
            word = argv[index]
            index += 1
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
                if self.stop_at_operand:
                    positional = True
        if len(operands) < self.minimum or self.maximum is not None and len(operands) > self.maximum:
            raise argument_error(f"wrong number of operands for {name}")
        return ParsedCommand(name, tuple(operands), options)


@dataclass(frozen=True)
class ParsedCommand:
    name: str
    operands: tuple[str, ...]
    options: dict = field(default_factory=dict)


SPECS = MappingProxyType(
    {
        "ls": Spec(flags="al"),
        "find": Spec(long_flags=("print0",), long_values=("type", "name", "maxdepth")),
        "stat": Spec(minimum=1),
        "tree": Spec(flags="a", values="L"),
        "mkdir": Spec(flags="p", minimum=1),
        "rmdir": Spec(minimum=1),
        "touch": Spec(flags="amc", minimum=1),
        "cp": Spec(flags="r", long_flags=("overwrite",), minimum=2),
        "mv": Spec(long_flags=("overwrite",), minimum=2),
        "rm": Spec(flags="rf", minimum=1),
        "du": Spec(flags="shalb", values="d", long_flags=("apparent-size",)),
        "cat": Spec(flags="n"),
        "head": Spec(values="nc"),
        "tail": Spec(values="nc"),
        "nl": Spec(values="bviws"),
        "diff": Spec(flags="u", minimum=2, maximum=2),
        "rg": Spec(flags="niFlvcq0", values="eCgAmB", long_flags=("files",), repeated=("e", "g")),
        "grep": Spec(flags="niFlrvcq", values="eCAmB", repeated=("e",)),
        "sed": Spec(flags="nE", values="e", repeated=("e",)),
        "wc": Spec(flags="lwc"),
        "sort": Spec(flags="nru", values="kt", repeated=("k",)),
        "uniq": Spec(flags="cdu"),
        "cut": Spec(flags="s", values="fd"),
        "tr": Spec(flags="dsc", minimum=1, maximum=2),
        "paste": Spec(flags="s", values="d"),
        "comm": Spec(flags="123", minimum=2, maximum=2),
        "echo": Spec(flags="n"),
        "date": Spec(flags="u", long_flags=("utc", "universal"), maximum=1),
        "sleep": Spec(minimum=1),
        "printf": Spec(minimum=1, stop_at_operand=True),
        "tee": Spec(flags="a", minimum=1),
        "seq": Spec(values="s", minimum=1, maximum=3, numeric_operands=True),
        "basename": Spec(minimum=1, maximum=2),
        "dirname": Spec(minimum=1, maximum=1),
        "jq": Spec(flags="rcne", long_values=("arg", "argjson"), repeated=("arg", "argjson")),
        "awk": Spec(values="Fv", repeated=("v",), minimum=1),
        "base64": Spec(flags="d", values="w"),
        "xxd": Spec(flags="pr", values="cgls"),
        "md5sum": Spec(),
        "sha256sum": Spec(),
        "xargs": Spec(flags="0r", values="n", stop_at_operand=True),
        "test": Spec(),
        "[": Spec(),
        "write": Spec(
            long_flags=("overwrite", "append"), long_values=("content", "expected-version"), minimum=1, maximum=1
        ),
        "edit": Spec(
            long_flags=("all",), long_values=("old", "new", "count", "expected-version"), minimum=1, maximum=1
        ),
    }
)


def parse_command(name, argv):
    if name not in SPECS:
        raise argument_error(f"unknown command: {name}")
    # find uses familiar single-dash long predicates, but accepts no arbitrary predicates.
    if name == "find":
        converted, ended = [], False
        for arg in argv:
            converted.append("--" + arg[1:] if not ended and arg in ("-type", "-name", "-maxdepth", "-print0") else arg)
            ended |= arg == "--"
        argv = converted
    # test's unary and numeric operators are operands, not command options.
    if name in ("test", "["):
        argv = ["--", *(argv[1:] if argv and argv[0] == "--" else argv)]
    # --arg/--argjson take a variable name and a value.
    if name == "jq":
        converted, index, ended = [], 0, False
        while index < len(argv):
            if not ended and argv[index] in ("--arg", "--argjson"):
                if index + 2 >= len(argv):
                    raise argument_error("jq variable requires a name and value")
                converted.extend((argv[index], argv[index + 1] + "=" + argv[index + 2]))
                index += 3
            else:
                converted.append(argv[index])
                ended |= argv[index] == "--"
                index += 1
        argv = converted
    return SPECS[name].parse(name, argv)
