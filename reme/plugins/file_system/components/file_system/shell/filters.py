"""Lower common sed and jq spellings to the operations of the pinned file engine."""

import json
import re
from contextlib import aclosing

from reme.plugins.file_system.runtime.text import bytes_source

from .parser import argument_error


def basic_sed(script):
    """Translate basic regular expressions, leaving replacements and delimiters alone."""
    pos = 0
    output = []

    def delimited(delimiter, pattern):
        nonlocal pos
        in_class = False
        while pos < len(script):
            char = script[pos]
            pos += 1
            if char == delimiter:
                output.append(char)
                return
            if char == "\\" and pos < len(script):
                escaped = script[pos]
                pos += 1
                if pattern and not in_class and escaped in "()+?{}|" and escaped != delimiter:
                    output.append(escaped)
                else:
                    output.append("\\" + escaped)
                continue
            if pattern:
                if not in_class and char in "()+?{}|":
                    output.append("\\")
                if char in "[]":
                    in_class = char == "["
            output.append(char)
        raise argument_error("unclosed sed delimiter")

    while pos < len(script):
        char = script[pos]
        pos += 1
        output.append(char)
        if char == "/":
            delimited("/", True)
        elif char == "s" and pos < len(script):
            delimiter = script[pos]
            pos += 1
            output.append(delimiter)
            delimited(delimiter, True)
            delimited(delimiter, False)
    return "".join(output)


def _jq_string(program, start, depth=0):
    """Translate interpolation into parenthesized native filters and tostring."""
    if depth > 32:
        raise argument_error("jq interpolation is too deeply nested")
    parts = []
    pos = literal = start + 1
    while pos < len(program):
        if program[pos] == '"':
            if not parts:
                return program[start : pos + 1], pos + 1
            if pos > literal:
                parts.append('"' + program[literal:pos] + '"')
            return "(" + " + ".join(parts) + ")", pos + 1
        if program.startswith(r"\(", pos):
            if pos > literal:
                parts.append('"' + program[literal:pos] + '"')
            pos += 2
            expr = []
            level = 1
            while pos < len(program) and level:
                char = program[pos]
                if char == '"':
                    text, pos = _jq_string(program, pos, depth + 1)
                    expr.append(text)
                    continue
                level += (char == "(") - (char == ")")
                if level:
                    expr.append(char)
                pos += 1
            if level:
                raise argument_error("unterminated jq interpolation")
            parts.append("((" + "".join(expr) + ") | tostring)")
            literal = pos
        else:
            pos += 2 if program[pos] == "\\" else 1
    raise argument_error("unterminated jq string")


def _jq_filters(program):
    """Split only top-level pipes. The engine parses and validates each filter."""
    pos = level = 0
    parts = []
    while pos < len(program):
        char = program[pos]
        if char == '"':
            text, pos = _jq_string(program, pos)
            parts.append(text)
            continue
        pos += 1
        level += (char in "([{") - (char in ")]}")
        if level == 0 and char == "|":
            yield "".join(parts).strip()
            parts.clear()
        else:
            parts.append(char)
    yield "".join(parts).strip()


def jq_stages(config):
    """Bind each top-level 'filter as $name | ...' without putting data into code."""
    program = config["program"]
    if r"\(" not in program and not re.search(r"\sas\s+\$", program):
        return (), config
    stages = []
    filters = []
    current = config
    for part in _jq_filters(program):
        binding = re.search(r"\sas\s+\$([A-Za-z_]\w*)$", part, re.ASCII)
        if not binding:
            filters.append(part)
            continue
        if len(stages) >= 8:
            raise argument_error("too many jq bindings")
        name = binding[1]
        filters.append("{input: ., value: (" + part[: binding.start()] + ")}")
        stages.append(
            (name, dict(current, program=" | ".join(filters), compact=True, raw_output=False, exit_status=False))
        )
        current = dict(current, null_input=False, slurp=False, variables={**current["variables"], name: None})
        filters.clear()
    if not filters:
        raise argument_error("jq binding needs a following filter")
    return tuple(stages), dict(current, program=" | ".join(filters))


async def run_bound_jq(plan, call, emit, files):
    """Forward compact JSON frames, preserving the original input for each binding."""
    engine = call.fs.engine
    status = 4 if plan.configuration["exit_status"] else 0

    async def evaluate(index, variables, **inputs):
        nonlocal status
        if index == len(plan.bindings):
            run = engine.run("jq", dict(plan.configuration, variables=variables), call, **inputs)
            async with aclosing(run.output()) as chunks:
                async for chunk in chunks:
                    await emit(chunk)
            if run.status != 4:
                status = run.status
            return
        name, config = plan.bindings[index]
        run = engine.run("jq", dict(config, variables=variables), call, **inputs)
        pending = bytearray()
        async with aclosing(run.output()) as chunks:
            async for chunk in chunks:
                call.consume("max_pipe_bytes", len(chunk))
                for piece in chunk.splitlines(keepends=True):
                    pending.extend(piece)
                    if piece.endswith(b"\n"):
                        call.consume("max_loop_iterations")
                        frame = json.loads(pending)
                        pending.clear()
                        data = json.dumps(frame["input"], ensure_ascii=False, allow_nan=False).encode()
                        await evaluate(index + 1, {**variables, name: frame["value"]}, source=bytes_source(data))

    await evaluate(0, plan.bindings[0][1]["variables"], files=files)
    return status
