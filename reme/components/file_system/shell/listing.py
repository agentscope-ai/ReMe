"""Directory traversal and metadata presentation over the authorized file view."""

import json
import time
from contextlib import aclosing
from fnmatch import fnmatchcase

from ....schema.file_system import FileSystemError
from ..runtime.files import ScopedFileOps
from .parser import argument_error, integer


def _stat_text(info):
    kind = "regular file" if info.kind == "file" else info.kind
    size = info.size if info.size is not None else "-"
    blocks = f"\tBlocks: {info.allocated_bytes // 512}" if info.allocated_bytes is not None else ""
    lines = [f"  File: {info.path}", f"  Size: {size}{blocks}\t{kind}"]
    if info.atime is not None:
        lines.append(f"Access: {info.atime.isoformat(' ')}")
    if info.mtime is not None:
        lines.append(f"Modify: {info.mtime.isoformat(' ')}")
    return "\n".join(lines)


async def stat_entries(command, call, stdin, emit, plan):
    files = ScopedFileOps(call)
    for path in command.operands:
        info = await files.stat(path)
        if "json" in command.options:
            report = json.dumps(info.as_dict(), default=str, ensure_ascii=False)
        else:
            report = _stat_text(info)
        await emit((report + "\n").encode())
    return 0


def human_size(value):
    size = float(value)
    for unit in "BKMGTPE":
        if size < 1024 or unit == "E":
            return f"{size:.1f}{unit}"
        size /= 1024


def _columns(info, opts):
    if "i" in opts:
        if info.file_id is None:
            raise FileSystemError("unsupported_operation", "backend does not provide file identifiers")
        yield info.file_id
    if "s" in opts:
        if info.allocated_bytes is None:
            raise FileSystemError("unsupported_operation", "backend does not provide allocation sizes")
        yield human_size(info.allocated_bytes) if "h" in opts else str((info.allocated_bytes + 1023) // 1024)
    if "l" in opts:
        yield "d" if info.kind == "directory" else "-"
        size = human_size(info.size or 0) if "h" in opts else str(info.size or 0)
        yield size.rjust(8)
        if "T" in opts or "t" in opts:
            yield info.mtime.isoformat() if info.mtime else "-"


async def list_entries(command, call, stdin, emit, plan):
    files, opts = ScopedFileOps(call), command.options
    roots = command.operands or (call.fs.default_root,)
    entries = []
    for root in roots:
        info = await files.stat(root, navigation="d" not in opts)
        if info.kind == "directory" and "d" not in opts:
            entries.extend([child async for child in files.iterdir(root, hidden="a" in opts)])
        else:
            entries.append(info)
    entries.sort(key=lambda item: item.path)
    if "t" in opts:
        entries.sort(key=lambda item: item.mtime.timestamp() if item.mtime else float("-inf"), reverse=True)
    mark_dirs = "p" in opts or ("d" not in opts and "1" not in opts)
    for entry in entries:
        name = str(entry.path) if "d" in opts else entry.path.name
        if entry.kind == "directory" and mark_dirs and not name.endswith("/"):
            name += "/"
        await emit((" ".join([*_columns(entry, opts), name]) + "\n").encode())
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
        key, separator, value = (word[2:] if word.startswith("--") else word[1:]).partition("=")
        if not word.startswith("-") or key not in (*spec.long_values, *spec.long_flags):
            raise argument_error(f"unsupported find expression: {word}")
        if key in spec.long_flags:
            if negate or separator:
                raise argument_error(f"invalid find action: {word}")
            options[key] = True
            continue
        if not separator:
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
        if info.mtime is None:
            raise FileSystemError("unsupported_operation", "backend does not provide modification times")
        age = (now - info.mtime.timestamp()) // 60
        sign, minutes = value
        return age > minutes if sign == "+" else age < minutes if sign == "-" else age == minutes
    if key == "iname":
        return fnmatchcase(info.path.name.casefold(), value.casefold())
    return fnmatchcase(info.path.name, value)


async def find(command, call, stdin, emit, plan):
    files, opts = ScopedFileOps(call), command.options
    now = time.time()
    separator = b"\0" if "print0" in opts else b"\n"
    for root in command.operands or (call.fs.default_root,):
        async with aclosing(files.walk(root, hidden=True, maxdepth=opts.get("maxdepth"))) as entries:
            async for info in entries:
                if any(
                    all(_matches(info, k, v, now) != negate for k, v, negate in group) for group in opts["predicates"]
                ):
                    await emit(str(info.path).encode() + separator)
    return 0
