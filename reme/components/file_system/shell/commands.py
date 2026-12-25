"""File and utility commands using the current authorized file view."""

import asyncio
import json
import math
import operator
import re
import time
from datetime import datetime, timezone

from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError, WriteCondition
from ....utils.timezone import resolve_timezone
from ..runtime.engine import EarlyClose
from ..runtime.files import ScopedFileOps
from ..runtime.operations import copy, remove
from .listing import human_size
from .parser import argument_error, integer

COMPARISONS = {
    "=": operator.eq,
    "!=": operator.ne,
    "-eq": operator.eq,
    "-ne": operator.ne,
    "-lt": operator.lt,
    "-le": operator.le,
    "-gt": operator.gt,
    "-ge": operator.ge,
}


def validate(command):
    name, opts = command.name, command.options
    if name in ("tree", "du"):
        for option in ("L", "d"):
            if option in opts:
                integer(opts[option])
    if command.name == "date":
        date_format(command)
    if command.name == "sleep":
        sleep_seconds(command)
    if name == "python" and not opts.get("c", "").strip():
        raise argument_error("Use python -c CODE or a literal here-document")
    if name == "od" and "c" not in opts:
        raise argument_error("od requires -c for character output")
    if name == "tee":
        if "create-only" in opts and ("a" in opts or "expected-version" in opts):
            raise argument_error("tee --create-only cannot be combined with -a or --expected-version")
        if "expected-version" in opts and (len(command.operands) != 1 or not opts["expected-version"]):
            raise argument_error("tee --expected-version requires a version and one target")


async def run_python(command, call, stdin, emit, plan):
    return await call.fs._python_runner.run(command.options["c"], call, stdin=stdin, emit=emit)


async def execute(command, call, stdin, emit, plan):
    name, args, opts = command.name, command.operands, command.options
    files = ScopedFileOps(call)
    if name in ("mkdir", "rmdir", "touch", "rm"):
        for path in args:
            if name == "mkdir":
                await files.mkdir(path, parents="p" in opts)
            elif name == "rmdir":
                await files.rmdir(path)
            elif name == "touch":
                info = await files.exists(path)
                if info is None:
                    if "c" in opts:
                        continue
                    try:
                        await files.write_bytes(path, b"", condition=WriteCondition("missing"))
                        continue
                    except FileSystemError as exc:
                        if exc.code != "already_exists":
                            raise
                    info = await files.stat(path)
                now = time.time_ns()
                await files.set_times(
                    path,
                    atime_ns=now if "a" in opts or "m" not in opts else None,
                    mtime_ns=now if "m" in opts or "a" not in opts else None,
                    expected_version=info.version,
                )
            else:
                try:
                    files.resolve(path, write=True)
                    await remove(files, await files.stat(path), "r" in opts)
                except FileSystemError as exc:
                    if exc.code != "not_found" or "f" not in opts:
                        raise
        return 0
    if name in ("cp", "mv"):
        sources, destination = args[:-1], RemePath.parse(args[-1])
        target_info = await files.exists(destination)
        target_directory = target_info is not None and target_info.kind == "directory"
        if len(sources) > 1 and not target_directory:
            raise argument_error("multiple sources require an existing destination directory")
        written = set()
        for source in sources:
            target = destination.child(RemePath.parse(source).name) if target_directory else destination
            if target in written:
                raise argument_error(f"cannot overwrite a destination just created by {name}: {target}")
            if name == "cp":
                await copy(files, await files.stat(source), target, recursive="r" in opts)
            else:
                await files.rename(source, target, overwrite=True)
            written.add(target)
        return 0
    if name == "stat":
        for path in args:
            info = await files.stat(path)
            await emit((json.dumps(info.as_dict(), default=str, ensure_ascii=False) + "\n").encode())
        return 0
    if name == "tree":
        depth = integer(opts["L"]) if "L" in opts else None
        for root in args or (call.fs.default_root,):
            root = RemePath.parse(root)
            async for info in files.walk(root, hidden="a" in opts, maxdepth=depth):
                relative = info.path.relative_to(root)
                text = "  " * len(relative) + (str(root) if not relative else info.path.name) + "\n"
                await emit(text.encode())
        return 0
    if name == "du":
        apparent = "b" in opts or "apparent-size" in opts
        seen = set()
        for root in args or (call.fs.default_root,):
            root = RemePath.parse(root)
            if not apparent and not files.capabilities(root).allocated_size:
                raise FileSystemError("unsupported_operation", "backend does not provide physical allocation sizes")
            entries = [entry async for entry in files.walk(root, hidden=True)]
            totals = {}
            for info in reversed(entries):
                if not apparent and (info.allocated_bytes is None or info.file_id is None):
                    info = await files.stat(info.path)
                value = info.size if apparent else info.allocated_bytes
                if value is None or not apparent and info.file_id is None:
                    raise FileSystemError("unsupported_operation", "backend does not provide allocation metadata")
                identity = info.file_id
                if info.file_id is not None and "l" not in opts and identity in seen:
                    value = 0
                seen.add(identity)
                totals[info.path] = totals.get(info.path, 0) + value
                parent = info.path.parent
                if parent != info.path:
                    totals[parent] = totals.get(parent, 0) + totals[info.path]
            for info in entries:
                if (
                    "s" in opts
                    and info.path != root
                    or "a" not in opts
                    and info.kind != "directory"
                    and info.path != root
                ):
                    continue
                if "d" in opts and len(info.path.relative_to(root)) > integer(opts["d"]):
                    continue
                value = totals[info.path]
                display = str(value if apparent else (value + 1023) // 1024)
                if "h" in opts:
                    display = human_size(value)
                await emit(f"{display}\t{info.path}\n".encode())
        return 0

    if name == "date":
        app = call.fs.app_context
        zone = app.app_config.timezone if app else None
        utc = any(key in opts for key in ("u", "utc", "universal"))
        now = datetime.now(timezone.utc if utc else resolve_timezone(zone))
        special = {"e": f"{now.day:2}", "s": str(math.floor(now.timestamp()))}
        text = DATE_DIRECTIVE.sub(
            lambda match: (
                special[match[1]] if match[1] in special else now.strftime(DATE_FORMATS.get(match[1], "%" + match[1]))
            ),
            date_format(command),
        )
        await emit((text + "\n").encode())
        return 0
    if name == "sleep":
        call.check()
        remaining = sleep_seconds(command)
        deadline = time.perf_counter() + remaining
        # Event-loop timers can fire up to one clock tick early.
        while True:
            await asyncio.sleep(remaining)
            call.check()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return 0
    if name in ("true", "false"):
        return int(name == "false")
    if name == "echo":
        await emit((" ".join(args) + ("" if "n" in opts else "\n")).encode())
        return 0
    if name in ("basename", "dirname"):
        path = RemePath.parse(args[0])
        value = path.name if name == "basename" else str(path.parent)
        if name == "basename" and len(args) == 2 and args[1] and value.endswith(args[1]):
            value = value[: -len(args[1])]
        await emit((value + "\n").encode())
        return 0
    if name in ("test", "["):
        if len(args) == 2:
            op, value = args
            if op in ("-n", "-z"):
                result = bool(value) if op == "-n" else not value
            else:
                info = await files.exists(value)
                if value.endswith("/") and info is not None and info.kind != "directory":
                    info = None
                result = info is not None and (
                    op == "-e"
                    or op == "-s"
                    and bool(info.size)
                    or op == "-f"
                    and info.kind == "file"
                    or op == "-d"
                    and info.kind == "directory"
                )
        elif len(args) == 3:
            left, op, right = args
            if op.startswith("-"):
                left, right = integer(left, minimum=None), integer(right, minimum=None)
            result = COMPARISONS[op](left, right)
        else:
            result = bool(args and args[0])
        if opts["negate"]:
            result = not result
        return int(not result)
    if name == "tee":
        for path in args:
            call.scope.require(path, write=True)
        data = bytearray()
        async for chunk in stdin:
            if len(data) + len(chunk) > call.limits.max_redirect_bytes:
                raise FileSystemError("limit_exceeded", "max_redirect_bytes exceeded")
            data.extend(chunk)
            if emit is not None:
                try:
                    await emit(chunk)
                except EarlyClose:
                    if not args:
                        raise
                    # The file targets still need complete input, even after head exits.
                    emit = None
        mode = "append" if "a" in opts else "create" if "create-only" in opts else "replace"
        content = bytes(data)
        for path in args:
            await call.fs.operations.write_bytes(
                path, content, call, mode=mode, expected_version=opts.get("expected-version")
            )
        return 0
    raise argument_error(f"no command handler for {name}")


DATE_DIRECTIVE = re.compile(r"%(.?)", re.DOTALL)
DATE_FORMATS = {"F": "%Y-%m-%d", "T": "%H:%M:%S", "R": "%H:%M", "n": "\n", "t": "\t", "%": "%%"}
DATE_CODES = frozenset("aAbBcdHIjmMpSUwWxXyYzZes") | DATE_FORMATS.keys()
SLEEP_DURATION = re.compile(r"([+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)([smhd]?)")


def date_format(command):
    value = command.operands[0] if command.operands else "+%a %b %e %T %Z %Y"
    if not value.startswith("+"):
        raise argument_error("date requires +FORMAT")
    for match in DATE_DIRECTIVE.finditer(value[1:]):
        if match[1] not in DATE_CODES:
            raise argument_error(f"unsupported date directive: %{match[1]}")
    return value[1:]


def sleep_seconds(command):
    total = 0.0
    for value in command.operands:
        match = SLEEP_DURATION.fullmatch(value)
        if match is None:
            raise argument_error(f"invalid sleep duration: {value}")
        total += float(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
        if not math.isfinite(total):
            raise argument_error("sleep duration must be finite")
    return total
