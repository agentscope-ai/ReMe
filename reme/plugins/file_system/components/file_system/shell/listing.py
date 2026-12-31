"""Directory traversal and metadata presentation over the authorized file view."""

import re
import time
from contextlib import aclosing
from datetime import datetime, timezone
from fnmatch import fnmatchcase

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.runtime.files import ScopedFileOps

from ..operations import OperandErrors
from .parser import argument_error, integer
from .paths import checked_operands


def _timestamp(ns):
    seconds, fraction = divmod(ns, 10**9)
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%d %H:%M:%S") + f".{fraction:09d} +0000"


_DIRECTIVE = re.compile(r"%(.?)", re.DOTALL)


def validate_stat(command):
    """Reject unsupported GNU conversions during preflight, before any writes."""
    for match in _DIRECTIVE.finditer(command.options.get("c", "")):
        key = match[1]
        if key and key in "aAbBCdDHLfgGhimNorRtTuUwWxXyzZ#0-+.'123456789":
            raise argument_error(f"unsupported stat directive: %{key}")


def _stat_format(info, template):
    kind = info.kind
    if kind == "file":
        kind = "regular empty file" if info.size == 0 else "regular file"
    values = {
        "n": str(info.path),
        "s": info.size,
        "F": kind,
        "%": "%",
        "Y": info.mtime_ns // 10**9 if info.mtime_ns is not None else None,
    }

    def field(match):
        key = match[1]
        if not key:
            return "%"
        if key not in values:
            return "?"
        return str(values[key]) if values[key] is not None else "-"

    return _DIRECTIVE.sub(field, template)


def _stat_text(info):
    kind = "regular file" if info.kind == "file" else info.kind
    size = info.size if info.size is not None else "-"
    blocks = f"\tBlocks: {info.allocated_bytes // 512}" if info.allocated_bytes is not None else ""
    lines = [f"  File: {info.path}", f"  Size: {size}{blocks}\t{kind}"]
    for label, stamp in (
        ("Access", info.atime_ns),
        ("Modify", info.mtime_ns),
        ("Change", info.ctime_ns),
        ("Birth", info.btime_ns),
    ):
        if stamp is not None:
            lines.append(f"{label}: {_timestamp(stamp)}")
    return "\n".join(lines)


async def stat_entries(command, call, stdin, emit, plan):
    files = ScopedFileOps(call)
    template = command.options.get("c")
    with OperandErrors(call) as errors:
        async for path in checked_operands(command, files, errors):
            try:
                info = await files.stat(path)
            except FileSystemError as exc:
                await errors.report(exc)
                continue
            report = _stat_text(info) if template is None else _stat_format(info, template)
            await emit((report + "\n").encode())
    return 0


def human_size(value):
    if value < 1024:
        return str(value)
    scale = 1
    for unit in "KMGTPE":
        scale *= 1024
        # GNU rounds up and shows tenths only for values below ten.
        tenths = (value * 10 + scale - 1) // scale
        if tenths < 100:
            return f"{tenths // 10}.{tenths % 10}{unit}"
        whole = (value + scale - 1) // scale
        if whole < 1024 or unit == "E":
            return f"{whole}{unit}"


def _columns(info, opts):
    if "i" in opts:
        if info.inode is None:
            raise FileSystemError("unsupported_operation", "backend does not provide file identifiers")
        yield str(info.inode)
    if "s" in opts:
        if info.allocated_bytes is None:
            raise FileSystemError("unsupported_operation", "backend does not provide allocation sizes")
        yield human_size(info.allocated_bytes) if "h" in opts else str((info.allocated_bytes + 1023) // 1024)
    if "l" in opts:
        yield "d" if info.kind == "directory" else "-"
        size = human_size(info.size or 0) if "h" in opts else str(info.size or 0)
        yield size.rjust(8)
        yield _timestamp(info.mtime_ns) if info.mtime_ns is not None else "-"


def _ordered(entries, opts):
    # In the C locale the slash participates in ordering, e.g. d-a precedes d/z.
    entries.sort(key=lambda item: item.path.relative)
    if "t" in opts:
        entries.sort(key=lambda item: item.mtime_ns if item.mtime_ns is not None else float("-inf"), reverse=True)
    return entries


def _listing_line(entry, name, opts):
    if entry.kind == "directory" and "p" in opts and not name.endswith("/"):
        name += "/"
    return (" ".join([*_columns(entry, opts), name]) + "\n").encode()


async def list_entries(command, call, stdin, emit, plan):
    files, opts = ScopedFileOps(call), command.options
    explicit, directories = [], []
    with OperandErrors(call, status=2) as errors:
        async for root in checked_operands(command, files, errors):
            try:
                info = await files.stat(root, navigation="d" not in opts)
            except FileSystemError as exc:
                await errors.report(exc)
                continue
            if info.kind == "directory" and "d" not in opts:
                directories.append(info)
            else:
                explicit.append(info)

        for entry in _ordered(explicit, opts):
            await emit(_listing_line(entry, str(entry.path), opts))

        # GNU ls counts failed operands when deciding whether to show directory headers.
        separator = "\n" if explicit else ""
        for directory in _ordered(directories, opts):
            try:
                children = [item async for item in files.iterdir(directory.path, hidden="a" in opts)]
            except FileSystemError as exc:
                await errors.report(exc)
                continue
            if len(command.operands) > 1:
                await emit(f"{separator}{directory.path}:\n".encode())
                separator = "\n"
            for entry in _ordered(children, opts):
                await emit(_listing_line(entry, entry.path.name, opts))
    return 0


def parse_find(argv, spec):
    """Parse start paths followed by OR groups of implicitly ANDed predicates."""
    index = 0
    while index < len(argv) and not argv[index].startswith("-") and argv[index] != "!":
        index += 1
    roots = argv[:index]
    groups, options, negate = [[]], {}, False
    while index < len(argv):
        word = argv[index]
        index += 1
        if word == "!":
            negate = not negate
            continue
        if word == "-o":
            if negate or not groups[-1]:
                raise argument_error("find -o needs a left predicate")
            groups.append([])
            continue
        key = word[1:]
        if not word.startswith("-") or key not in (*spec.long_values, *spec.long_flags):
            raise argument_error(f"unsupported find expression: {word}")
        if key in spec.long_flags:
            options[key] = True
            groups[-1].append((key, None, negate))
            negate = False
            continue
        if index == len(argv):
            raise argument_error(f"find {word} needs a value")
        value = argv[index]
        index += 1
        if key == "maxdepth":
            if negate:
                raise argument_error("find cannot negate -maxdepth")
            options[key] = integer(value)
            continue
        if key == "type" and value not in {"f", "d"}:
            raise argument_error("find -type supports f or d")
        if key == "mmin":
            sign = value[:1] if value.startswith(("+", "-")) else ""
            digits = value[len(sign) :]
            if not digits.isdecimal():
                raise argument_error("find -mmin needs a minute count")
            value = sign, integer(digits)
        groups[-1].append((key, value, negate))
        negate = False
    if negate or len(groups) > 1 and not groups[-1]:
        raise argument_error("missing find predicate")
    return roots, {**options, "predicates": groups}


def _matches(info, key, value, now):
    if key == "type":
        return info.kind == ("file" if value == "f" else "directory")
    if key == "mmin":
        if info.mtime_ns is None:
            raise FileSystemError("unsupported_operation", "backend does not provide modification times")
        age = (now - info.mtime_ns / 10**9) // 60
        sign, minutes = value
        return age > minutes if sign == "+" else age < minutes if sign == "-" else age == minutes
    if key == "iname":
        return fnmatchcase(info.path.name.casefold(), value.casefold())
    return fnmatchcase(info.path.name, value)


async def _find_entries(command, files, errors):
    maxdepth = command.options.get("maxdepth")
    async for root in checked_operands(command, files, errors):
        try:
            async with aclosing(files.walk(root, hidden=True, maxdepth=maxdepth)) as entries:
                async for info in entries:
                    yield info
        except FileSystemError as exc:
            await errors.report(exc)


async def find(command, call, stdin, emit, plan):
    files, opts = ScopedFileOps(call), command.options
    now = time.time()
    with OperandErrors(call) as errors:
        async with aclosing(_find_entries(command, files, errors)) as entries:
            async for info in entries:
                for group in opts["predicates"]:
                    for key, value, negate in group:
                        if key == "print0":
                            await emit(str(info.path).encode() + b"\0")
                            result = True
                        else:
                            result = _matches(info, key, value, now)
                        if result == negate:
                            break
                    else:
                        if "print0" not in opts:
                            await emit(str(info.path).encode() + b"\n")
                        break
    return 0
