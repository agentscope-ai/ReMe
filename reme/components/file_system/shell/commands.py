"""File and utility commands using the current authorized file view."""

import asyncio
import codecs
import fnmatch
import json
import math
import re
import time
from datetime import datetime, timezone

from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError, WriteCondition
from ..runtime.files import ScopedFileOps
from ..runtime.operations import copy, remove
from .parser import argument_error, integer


def validate(command):
    name, opts = command.name, command.options
    if name == "find":
        if opts.get("type", "f") not in ("f", "d"):
            raise argument_error("find -type supports f or d")
        if "maxdepth" in opts:
            integer(opts["maxdepth"])
    if name in ("tree", "du"):
        for option in ("L", "d"):
            if option in opts:
                integer(opts[option])
    if command.name == "date":
        date_format(command)
    if command.name == "sleep":
        sleep_seconds(command)
    if command.name in ("test", "["):
        test_arguments(command)
    if command.name == "xargs" and "n" in command.options:
        integer(command.options["n"], minimum=1)


async def run_python(command, call, stdin, emit, plan):
    from ....schema.python_execution import PythonRequest
    from ..python.rpc import inside_python

    if inside_python.get() or call.scope.ops is not None and "python" not in call.scope.ops:
        raise FileSystemError("permission_denied", "Python is unavailable in this scope")
    result = await call.fs._python_runner.run(PythonRequest(code=command.options.get("c")), call, stdin=stdin)
    await emit(result.stdout.encode())
    if result.stderr and call.stderr is not None:
        await call.stderr.write(result.stderr.encode())
    return result.exit_code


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
        sources, destination = args[:-1], args[-1]
        target_info = await files.exists(destination)
        target_directory = target_info is not None and target_info.kind == "directory"
        if len(sources) > 1 and not target_directory:
            raise argument_error("multiple sources require an existing destination directory")
        for source in sources:
            target = RemePath.parse(destination).child(RemePath.parse(source).name) if target_directory else destination
            if name == "cp":
                await copy(
                    files, await files.stat(source), target, recursive="r" in opts, overwrite="overwrite" in opts
                )
            else:
                await files.rename(source, target, overwrite="overwrite" in opts)
        return 0
    if name == "stat":
        for path in args:
            info = await files.stat(path)
            await emit((json.dumps(info.as_dict(), default=str, ensure_ascii=False) + "\n").encode())
        return 0
    if name == "ls":
        for path in args or (call.fs.default_root,):
            info = await files.stat(path, navigation=True)
            entries = (
                [child async for child in files.iterdir(path, hidden="a" in opts)]
                if info.kind == "directory"
                else [info]
            )
            for child in sorted(entries, key=lambda item: item.path):
                basename = child.path.name
                prefix = f"{'d' if child.kind == 'directory' else '-'} {child.size or 0:>8} " if "l" in opts else ""
                await emit((prefix + basename + ("/" if child.kind == "directory" else "") + "\n").encode())
        return 0
    if name in ("find", "tree"):
        depth = integer(opts["L"]) if "L" in opts else integer(opts["maxdepth"]) if "maxdepth" in opts else None
        roots = args or (call.fs.default_root,)
        for root in roots:
            root = RemePath.parse(root)
            async for info in files.walk(root, hidden=name == "tree" and "a" in opts, maxdepth=depth):
                if name == "find":
                    if "type" in opts and (info.kind == "file") != (opts["type"] == "f"):
                        continue
                    if not fnmatch.fnmatchcase(info.path.name, opts.get("name", "*")):
                        continue
                    text = str(info.path) + ("\0" if "print0" in opts else "\n")
                else:
                    relative = info.path.relative_to(RemePath.parse(root))
                    level = len(relative)
                    text = "  " * level + (str(root) if not relative else info.path.name) + "\n"
                await emit(text.encode())
        return 0
    if name == "du":
        apparent = "b" in opts or "apparent-size" in opts
        seen = set()
        for root in args or (call.fs.default_root,):
            root = RemePath.parse(root)
            if not apparent and not files.capabilities(root).allocated_size:
                raise FileSystemError("unsupported_operation", "backend does not provide physical allocation sizes")
            entries = [entry async for entry in files.walk(root)]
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
                    size, unit = float(value), "B"
                    for unit in ("B", "K", "M", "G", "T"):
                        if size < 1024:
                            break
                        size /= 1024
                    display = f"{size:.1f}{unit}"
                await emit(f"{display}\t{info.path}\n".encode())
        return 0

    if name == "date":
        now = datetime.now(timezone.utc)
        if not any(key in opts for key in ("u", "utc", "universal")):
            now = now.astimezone()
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
        await asyncio.sleep(sleep_seconds(command))
        call.check()
        return 0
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
    files = ScopedFileOps(call)
    if name in ("test", "["):
        args = test_arguments(command)
        if len(args) == 2:
            operator, value = args
            if operator in ("-n", "-z"):
                result = bool(value) if operator == "-n" else not value
            else:
                info = await files.exists(value)
                result = info is not None and (
                    operator == "-e"
                    or operator == "-s"
                    and bool(info.size)
                    or operator == "-f"
                    and info.kind == "file"
                    or operator == "-d"
                    and info.kind == "directory"
                )
        elif len(args) == 3:
            left, operator, right = args
            if operator.startswith("-"):
                left, right = int(left), int(right)
            result = {
                "=": lambda: left == right,
                "!=": lambda: left != right,
                "-eq": lambda: left == right,
                "-ne": lambda: left != right,
                "-lt": lambda: left < right,
                "-le": lambda: left <= right,
                "-gt": lambda: left > right,
                "-ge": lambda: left >= right,
            }[operator]()
        else:
            result = bool(args and args[0])
        return 0 if result else 1
    if name == "tee":
        for path in args:
            call.scope.require(path, write=True)
        data = bytearray()
        async for chunk in stdin:
            if len(data) + len(chunk) > call.limits.max_redirect_bytes:
                raise FileSystemError("limit_exceeded", "max_redirect_bytes exceeded")
            data.extend(chunk)
            await emit(chunk)
        for path in args:
            if "a" in opts:
                await call.fs.operations.append_bytes(path, bytes(data), call)
            else:
                await files.write_bytes(path, bytes(data))
        return 0
    if name == "xargs":
        target = args[0] if args else "echo"
        prefix = list(args[1:])
        capacity = min(
            integer(opts.get("n", call.limits.max_xargs_batch_args), minimum=1),
            call.limits.max_xargs_batch_args - len(prefix) - 1,
        )
        if capacity < 1:
            raise argument_error("xargs static argv exceeds the argument limit")
        batch, ran, status = [], False, 0
        base_bytes = sum(len(value.encode()) + 1 for value in [target, *prefix])
        batch_bytes = base_bytes

        async def dispatch(values):
            count = sum(len(value.encode()) + 1 for value in [target, *prefix, *values])
            if count > call.limits.max_xargs_arg_bytes:
                raise FileSystemError("limit_exceeded", "max_xargs_arg_bytes exceeded")
            return await call.fs.executor.run_argv([target, *prefix, *values], call, _empty(), emit)

        async for item in _items(stdin, nul="0" in opts, limit=call.limits.max_xargs_arg_bytes):
            call.consume("max_xargs_items")
            item_bytes = len(item.encode()) + 1
            if base_bytes + item_bytes > call.limits.max_xargs_arg_bytes:
                raise FileSystemError("limit_exceeded", "xargs item exceeds max_xargs_arg_bytes")
            if batch and (len(batch) == capacity or batch_bytes + item_bytes > call.limits.max_xargs_arg_bytes):
                code = await dispatch(batch)
                if code == 255:
                    return 124
                status = 123 if code else status
                ran, batch = True, []
                batch_bytes = base_bytes
            batch.append(item)
            batch_bytes += item_bytes
        if batch or not ran and "r" not in opts:
            code = await dispatch(batch)
            status = 124 if code == 255 else 123 if code else status
        return status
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


def test_arguments(command):
    args = list(command.operands)
    if command.name == "[":
        if not args or args.pop() != "]":
            raise argument_error("[ requires a closing ]")
    if len(args) == 2 and args[0] in ("-e", "-f", "-d", "-s", "-n", "-z"):
        return args
    if len(args) == 3 and args[1] in ("=", "!=", "-eq", "-ne", "-lt", "-le", "-gt", "-ge"):
        if args[1].startswith("-"):
            try:
                int(args[0]), int(args[2])
            except ValueError as exc:
                raise argument_error("test requires integer operands") from exc
        return args
    if len(args) <= 1:
        return args
    raise argument_error("unsupported test expression")


async def _empty():
    if False:
        yield b""


async def _items(source, *, nul, limit):
    decoder, word, quote, escaped, active = (codecs.getincrementaldecoder("utf-8")(), [], None, False, False)
    async for chunk in source:
        try:
            text = decoder.decode(chunk)
        except UnicodeError as exc:
            raise argument_error("xargs input must be UTF-8") from exc
        for char in text:
            separator = char == "\0" if nul else char.isspace() and quote is None and not escaped
            if separator:
                if active:
                    yield "".join(word)
                word, active = [], False
            elif not nul and escaped:
                word.append(char)
                escaped, active = False, True
            elif not nul and char == "\\" and quote != "'":
                escaped, active = True, True
            elif not nul and char in "'\"" and (quote is None or quote == char):
                quote = char if quote is None else None
                active = True
            else:
                word.append(char)
                active = True
            if len(word) > limit:
                raise FileSystemError("limit_exceeded", "xargs item is too large")
    try:
        decoder.decode(b"", final=True)
    except UnicodeError as exc:
        raise argument_error("xargs input must be UTF-8") from exc
    if quote is not None or escaped:
        raise argument_error("unterminated xargs quote or escape")
    if active:
        yield "".join(word)
