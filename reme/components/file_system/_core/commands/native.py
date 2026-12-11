"""Translate command options into the native library's typed configurations."""

import json
import re
from dataclasses import dataclass

from ..spec import argument_error, integer


@dataclass(frozen=True)
class NativePlan:
    kind: str
    configuration: dict
    paths: tuple[str, ...]
    mode: str = "bytes"


def _sort_key(value):
    match = re.fullmatch(r"(\d+)(?:\.(\d+))?([nr]*)(?:,(\d+)(?:\.(\d+))?([nr]*))?", value)
    if match is None:
        raise argument_error("invalid sort key")
    start, char, flags, end, last, endflags = match.groups()
    modifiers = flags + (endflags or "")
    return dict(
        start_field=integer(start, minimum=1),
        start_char=integer(char or 1, minimum=1),
        end_field=integer(end, minimum=1) if end else None,
        end_char=integer(last, minimum=1) if last else None,
        numeric=True if "n" in modifiers else None,
        reverse=True if "r" in modifiers else None,
    )


def native_plan(command):
    name, args, opts = command.name, command.operands, command.options
    paths, mode = args, "bytes"
    if name in ("head", "tail"):
        if "n" in opts and "c" in opts:
            raise argument_error("-n and -c cannot be combined")
        value = opts.get("c", opts.get("n", "10"))
        from_start = value.startswith("+")
        config = dict(count=integer(value), unit="bytes" if "c" in opts else "lines", from_start=from_start)
        mode = "bytes" if "c" in opts else "text"
        kind = name
    elif name == "nl":
        if opts.get("b", "t") not in ("a", "t"):
            raise argument_error("nl -b supports a or t")
        kind, config = "nl", dict(
            number_mode="all" if opts.get("b") == "a" else "nonempty",
            start=integer(opts.get("v", 1), minimum=None),
            increment=integer(opts.get("i", 1), minimum=None),
            width=integer(opts.get("w", 6), minimum=1),
            separator=opts.get("s", "\t"),
        )
    elif name == "wc":
        kind, config = "wc", {}
    elif name in ("md5sum", "sha256sum"):
        kind, config = "digest", {"algorithm": "md5" if name == "md5sum" else "sha256"}
    elif name == "cut":
        if "f" not in opts:
            raise argument_error("cut requires -f LIST")
        ranges = []
        for part in opts["f"].split(","):
            if "-" in part:
                first, last = part.split("-", 1)
                ranges.append([integer(first or 1, minimum=1), integer(last, minimum=1) if last else None])
            else:
                value = integer(part, minimum=1)
                ranges.append([value, value])
        kind, config = "cut", dict(ranges=ranges, delimiter=opts.get("d", "\t"), suppress_undelimited="s" in opts)
    elif name == "uniq":
        kind, config = "uniq", dict(count="c" in opts, only_duplicates="d" in opts, only_unique="u" in opts)
    elif name == "sort":
        kind, config = "sort", dict(
            numeric="n" in opts,
            reverse="r" in opts,
            unique="u" in opts,
            keys=[_sort_key(key) for key in opts.get("k", [])],
            delimiter=opts.get("t"),
        )
    elif name == "tr":
        kind, paths = "tr", ()
        config = dict(
            set1=args[0],
            set2=args[1] if len(args) > 1 else "",
            delete="d" in opts,
            squeeze="s" in opts,
            complement="c" in opts,
        )
    elif name == "base64":
        kind, config = "base64", dict(decode="d" in opts, wrap_columns=integer(opts.get("w", 76)))
    elif name == "xxd":
        kind, config = "hex", dict(
            reverse="r" in opts,
            plain="p" in opts,
            columns=integer(opts.get("c", 16), minimum=1),
            group=integer(opts.get("g", 2)),
            skip=integer(opts.get("s", 0)),
            length=integer(opts["l"]) if "l" in opts else None,
        )
    elif name == "printf":
        kind, config, paths, mode = "format", dict(format=args[0], arguments=list(args[1:])), (), "generate"
    elif name == "seq":
        start, step, end = (
            ("1", "1", args[0]) if len(args) == 1 else ((args[0], "1", args[1]) if len(args) == 2 else args)
        )
        kind, config, paths, mode = (
            "sequence",
            dict(start=start, step=step, end=end, separator=opts.get("s", "\n")),
            (),
            "generate",
        )
    elif name == "sed":
        scripts = opts.get("e", [])
        if not scripts:
            if not args:
                raise argument_error("sed requires a program")
            scripts, paths = [args[0]], args[1:]
        kind, config, mode = "sed", dict(scripts=scripts, quiet="n" in opts), "files"
    elif name == "jq":
        variables = {}
        for flag in ("arg", "argjson"):
            for assignment in opts.get(flag, []):
                key, _, value = assignment.partition("=")
                if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
                    raise argument_error("invalid jq variable name")
                try:
                    variables[key] = json.loads(value) if flag == "argjson" else value
                except ValueError as exc:
                    raise argument_error("invalid --argjson value") from exc
        kind, paths = "jq", args[1:]
        config = dict(
            program=args[0] if args else ".",
            raw_output="r" in opts,
            compact="c" in opts,
            null_input="n" in opts,
            exit_status="e" in opts,
            variables=variables,
        )
        mode = "generate" if "n" in opts else "files"
    elif name == "awk":
        assignments = {}
        for value in opts.get("v", []):
            key, separator, text = value.partition("=")
            if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
                raise argument_error("awk -v requires NAME=value")
            assignments[key] = text
        kind, config, paths, mode = (
            "awk",
            dict(program=args[0], field_separator=opts.get("F"), assignments=assignments),
            args[1:],
            "files",
        )
    elif name == "diff":
        kind, config, mode = "diff", dict(labels=list(args)), "multi-text"
    elif name == "paste":
        kind, config, mode = (
            "paste",
            dict(input_count=len(args) or 1, delimiters=opts.get("d", "\t"), serial="s" in opts),
            "multi",
        )
    elif name == "comm":
        kind, config, mode = "comm", dict(suppress_columns=[int(key) for key in "123" if key in opts]), "multi"
    else:
        return None
    if mode.startswith("multi") and paths.count("-") > 1:
        raise argument_error("the same stdin cannot supply multiple inputs")
    if mode == "generate" and paths:
        raise argument_error("this generation mode does not accept files")
    return NativePlan(kind, config, tuple(paths), mode)
