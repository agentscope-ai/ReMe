"""Small value, output, and internal argv-dispatch commands."""

import asyncio
import codecs
import math
import posixpath
import re
from datetime import datetime, timezone

from .....schema.file_system import FileSystemError
from ..files import ScopedFileOps
from ..spec import argument_error, integer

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


def validate(command):
    if command.name == "date":
        date_format(command)
    if command.name == "sleep":
        sleep_seconds(command)
    if command.name in ("test", "["):
        test_arguments(command)
    if command.name == "xargs" and "n" in command.options:
        integer(command.options["n"], minimum=1)


async def execute(command, call, stdin, emit):
    name, args, opts = command.name, command.operands, command.options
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
        path = args[0].rstrip("/") or "/"
        value = (
            ("/" if path == "/" else posixpath.basename(path)) if name == "basename" else posixpath.dirname(path) or "."
        )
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
    raise argument_error(f"no utility handler for {name}")


async def _empty():
    if False:
        yield b""


async def _items(source, *, nul, limit):
    decoder, word, quote, escaped, active = codecs.getincrementaldecoder("utf-8")(), [], None, False, False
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
