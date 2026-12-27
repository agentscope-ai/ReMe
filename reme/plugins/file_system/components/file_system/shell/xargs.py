"""Bounded argument batches for a fixed, registered command. No shell re-parsing."""

import codecs

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.runtime.text import bytes_source

from ..operations import OperandErrors, OperandFailure
from .parser import argument_error, integer
from .words import DYNAMIC, check_dynamic_option


def validate(command):
    opts = command.options
    if "I" in opts:
        if not opts["I"] or "n" in opts:
            raise argument_error("xargs -I needs a nonempty placeholder and cannot be used with -n")
        if command.operands and opts["I"] in command.operands[0]:
            raise argument_error("xargs target must be static")
    if "n" in opts:
        integer(opts["n"], minimum=1)


def argv(command, items, limits):
    target, *prefix = command.operands or ("echo",)
    marker = command.options.get("I")
    if marker:
        item = items[0]
        # Check the projected size before repeating a large input across many placeholders.
        delta = len(item.encode()) - len(marker.encode())
        size = sum(len(arg.encode()) + arg.count(marker) * delta + 1 for arg in prefix)
        if size > limits.max_xargs_arg_bytes:
            raise FileSystemError("limit_exceeded", "max_xargs_arg_bytes exceeded")
        result = [target]
        after_options = False
        for arg in prefix:
            value = arg.replace(marker, item)
            if marker in arg and not after_options:
                check_dynamic_option(arg.replace(marker, DYNAMIC), value)
            elif arg == "--":
                after_options = True
            result.append(value)
    else:
        if "--" not in prefix:
            for item in items:
                check_dynamic_option(DYNAMIC, item)
        result = [target, *prefix, *items]
    if (
        len(result) > limits.max_xargs_batch_args
        or sum(len(arg.encode()) + 1 for arg in result) > limits.max_xargs_arg_bytes
    ):
        raise FileSystemError("limit_exceeded", "xargs batch limit exceeded")
    return result


async def execute(command, call, stdin, emit, plan):
    status = 0
    with OperandErrors(call, status=123) as errors:
        async for batch in _batches(command, stdin, call):
            target = argv(command, batch, call.limits)
            try:
                code = await call.fs.executor.run_argv(target, call, bytes_source(b""), emit)
            except (OperandFailure, FileSystemError) as exc:
                await errors.report(exc)
                continue
            if code == 255:
                errors.first = None
                return 124
            if code:
                status = 123
    return status


async def _batches(command, stdin, call):
    opts, limits = command.options, call.limits
    fixed = command.operands or ("echo",)
    capacity = min(
        integer(opts.get("n", limits.max_xargs_batch_args), minimum=1), limits.max_xargs_batch_args - len(fixed)
    )
    if capacity < 1 and "I" not in opts:
        raise argument_error("xargs static argv exceeds the argument limit")
    available = limits.max_xargs_arg_bytes - sum(len(arg.encode()) + 1 for arg in fixed)
    batch, remaining = [], available
    async for item in _items(stdin, nul="0" in opts, lines="I" in opts, limit=limits.max_xargs_arg_bytes):
        call.consume("max_xargs_items")
        if "I" in opts:
            yield [item]
            continue
        size = len(item.encode()) + 1
        if size > available:
            raise FileSystemError("limit_exceeded", "xargs item exceeds max_xargs_arg_bytes")
        if batch and (len(batch) == capacity or size > remaining):
            yield batch
            batch, remaining = [], available
        batch.append(item)
        remaining -= size
    if batch or "r" not in opts and "I" not in opts:
        yield batch


async def _items(source, *, nul, limit, lines=False):
    decoder, word, quote, escaped, active = (codecs.getincrementaldecoder("utf-8")(), [], None, False, False)
    async for chunk in source:
        try:
            text = decoder.decode(chunk)
        except UnicodeError as exc:
            raise argument_error("xargs input must be UTF-8") from exc
        for char in text:
            if char == "\0" and not nul:
                raise argument_error("use xargs -0 for NUL-separated items")
            separator = (
                char == "\0" if nul else (char == "\n" if lines else char.isspace()) and quote is None and not escaped
            )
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
