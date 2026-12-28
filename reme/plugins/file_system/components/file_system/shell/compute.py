"""Native command plans, input selection, and result presentation."""

import json
import re
from contextlib import aclosing
from dataclasses import dataclass

from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.runtime.files import ScopedFileOps
from reme.plugins.file_system.runtime.text import (
    bytes_source,
    joined,
    joined_files,
    named,
    snapshot,
    source,
)
from reme.plugins.file_system.schema.storage import WriteCondition

from ..engine import consumes_all
from ..operations import OperandErrors
from ..patterns import FileGlobs
from .filters import basic_sed, jq_stages, run_bound_jq
from .parser import argument_error, integer
from .paths import checked_operands


@dataclass(frozen=True)
class NativePlan:
    kind: str
    configuration: dict
    paths: tuple[str, ...]
    mode: str = "bytes"
    globs: FileGlobs | None = None
    bindings: tuple[tuple[str, dict], ...] = ()

    def configurations(self):
        for _, config in self.bindings:
            yield config
        yield self.configuration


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
        count = integer(value.removeprefix("-"))
        from_start = name == "tail" and value.startswith("+")
        unit = "bytes" if "c" in opts else "lines"
        mode = "bytes" if "c" in opts else "text"
        if name == "head" and value.startswith("-"):
            mode = "exclude_end"
        elif from_start and unit == "bytes":
            mode = "skip_bytes"
        config = dict(
            count=max(count, 1) if from_start and unit == "lines" else count,
            unit=unit,
            from_start=from_start and unit == "lines",
        )
    elif name == "nl":
        if opts.get("b", "t") not in ("a", "t"):
            raise argument_error("nl -b supports a or t")
        config = dict(
            number_mode="all" if opts.get("b") == "a" else "nonempty",
            start=integer(opts.get("v", 1), minimum=None),
            increment=integer(opts.get("i", 1), minimum=None),
            width=integer(opts.get("w", 6), minimum=1),
            separator=opts.get("s", "\t"),
        )
    elif name == "wc":
        config = {}
    elif name in ("md5sum", "sha256sum"):
        config = {"algorithm": "md5" if name == "md5sum" else "sha256"}
    elif name == "cut":
        if ("f" in opts) == ("c" in opts):
            raise argument_error("cut requires either -f LIST or -c LIST")
        if "c" in opts and ("d" in opts or "s" in opts):
            raise argument_error("-d and -s require field mode")
        ranges = []
        for part in (opts["c"] if "c" in opts else opts["f"]).split(","):
            if not re.fullmatch(r"[0-9]+(?:-[0-9]*)?|-[0-9]+", part):
                raise argument_error("invalid cut range")
            if "-" in part:
                first, last = part.split("-", 1)
                ranges.append([integer(first or 1, minimum=1), integer(last, minimum=1) if last else None])
            else:
                value = integer(part, minimum=1)
                ranges.append([value, value])
        config = dict(ranges=ranges, delimiter=opts.get("d", "\t"), suppress_undelimited="s" in opts)
        if "c" in opts:
            mode = "text"
            config["characters"] = True
    elif name == "uniq":
        config = dict(count="c" in opts, only_duplicates="d" in opts, only_unique="u" in opts)
    elif name == "sort":
        config = dict(
            numeric="n" in opts,
            reverse="r" in opts,
            unique="u" in opts,
            keys=[_sort_key(key) for key in opts.get("k", [])],
            delimiter=opts.get("t"),
        )
        if "h" in opts:
            config["human_numeric"] = True
    elif name == "tr":
        paths = ()
        config = dict(
            set1=args[0],
            set2=args[1] if len(args) > 1 else "",
            delete="d" in opts,
            squeeze="s" in opts,
            complement="c" in opts,
        )
    elif name == "base64":
        config = dict(decode="d" in opts, wrap_columns=integer(opts.get("w", 76)))
    elif name == "xxd":
        config = dict(
            reverse="r" in opts,
            plain="p" in opts,
            columns=integer(opts.get("c", 16), minimum=1),
            group=integer(opts.get("g", 2)),
            skip=integer(opts.get("s", 0)),
            length=integer(opts["l"]) if "l" in opts else None,
        )
    elif name == "printf":
        config, paths, mode = (dict(format=args[0], arguments=list(args[1:])), (), "generate")
    elif name == "seq":
        start, step, end = (
            ("1", "1", args[0]) if len(args) == 1 else ((args[0], "1", args[1]) if len(args) == 2 else args)
        )
        config, paths, mode = (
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
        if command.in_place and (not paths or "-" in paths):
            raise argument_error("sed -i requires file paths, not stdin")
        if "E" not in opts:
            scripts = [basic_sed(script) for script in scripts]
        config, mode = dict(scripts=scripts, quiet="n" in opts), "files"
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
        paths = args[1:]
        config = dict(
            program=args[0] if args else ".",
            raw_output="r" in opts,
            compact="c" in opts,
            null_input="n" in opts,
            exit_status="e" in opts,
            slurp="s" in opts,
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
        config, paths, mode = (
            dict(program=args[0], field_separator=opts.get("F"), assignments=assignments),
            args[1:],
            "files",
        )
    elif name == "diff":
        if "r" in opts and "-" in paths:
            raise argument_error("recursive diff requires two paths")
        config, mode = dict(labels=list(args), context=3 if "u" in opts else 0), "multi-text"
    elif name == "paste":
        config, mode = (
            dict(input_count=len(args) or 1, delimiters=opts.get("d", "\t"), serial="s" in opts),
            "multi",
        )
    elif name == "comm":
        config, mode = (dict(suppress_columns=[int(key) for key in "123" if key in opts]), "multi")
    else:
        raise argument_error(f"No native execution plan for {name}")
    if mode.startswith("multi") and paths.count("-") > 1:
        raise argument_error("the same stdin cannot supply multiple inputs")
    if mode == "generate" and paths:
        raise argument_error("this generation mode does not accept files")
    if name == "jq":
        bindings, config = jq_stages(config)
        return NativePlan("jq", config, tuple(paths), mode, bindings=bindings)
    return NativePlan(command.spec.native, config, tuple(paths), mode)


def search_plan(command):
    opts, args = command.options, command.operands
    patterns = opts.get("e", [])
    if not patterns and not opts.get("files"):
        if not args:
            raise argument_error("search requires a pattern")
        patterns, args = [args[0]], args[1:]
    if "F" in opts and "E" in opts:
        raise argument_error("conflicting matchers specified")
    fixed = "F" in opts
    if len(patterns) > 1 or "x" in opts:
        pattern = "|".join("(?:" + (re.escape(p) if fixed else p) + ")" for p in patterns)
        if "x" in opts:
            pattern = "^(?:" + pattern + ")$"
        fixed = False
    else:
        pattern = patterns[0] if patterns else ""
    # grep counts selected lines even with -co. rg -co counts individual matches.
    only_matching = "o" in opts and (command.name == "rg" or "c" not in opts)
    context = integer(opts.get("C", 0))
    config = dict(
        pattern=pattern,
        fixed=fixed,
        ignore_case="i" in opts,
        context_before=integer(opts.get("B", context)),
        context_after=integer(opts.get("A", context)),
        invert="v" in opts,
        count_only="c" in opts,
        quiet="q" in opts,
        files_with_matches="l" in opts,
        only_matching=only_matching,
        max_count=integer(opts["m"]) if "m" in opts else None,
    )
    if command.name == "grep" and only_matching:
        config.update(context_before=0, context_after=0)
    return NativePlan(command.spec.native, config, tuple(args), globs=FileGlobs(opts.get("g", ())))


async def _sed_in_place(plan, paths, call):
    files = ScopedFileOps(call)
    for path in paths:
        files.resolve(path, write=True)
    for path in paths:
        doc = await snapshot(files, path)
        condition = WriteCondition.match(doc.change_token, require_writable=True)
        data = bytes_source(doc.text.encode())
        run = call.fs.engine.run(plan.kind, plan.configuration, call, files=named(("-",), call, data))
        output = bytearray()
        async with aclosing(run.output()) as chunks:
            async for chunk in chunks:
                if len(output) + len(chunk) > call.limits.max_file_bytes:
                    raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
                output.extend(chunk)
        if run.status:
            return run.status
        text = output.decode()
        if text != doc.text:
            await files.write_bytes(path, doc.encode(text), condition=condition)
    return 0


async def _slice_stream(plan, stream, emit, call):
    """Signed head/tail counts not represented by the engine's unsigned count."""
    count = plan.configuration["count"]
    skip = max(0, count - 1)
    pending = bytearray()
    lines = 0
    by_line = plan.configuration["unit"] == "lines"
    limit = call.fs.engine.operation_limits["max_output_bytes"]
    async for chunk in stream:
        if plan.mode == "skip_bytes":
            if skip >= len(chunk):
                skip -= len(chunk)
                continue
            output = chunk[skip:]
            skip = 0
        else:
            pending.extend(chunk)
            if by_line:
                lines += chunk.count(b"\n")
                # A nonempty final fragment counts as a line as well.
                excess = lines + int(not pending.endswith(b"\n")) - count
                end = 0
                for _ in range(min(lines, excess)):
                    end = pending.index(10, end) + 1
                    lines -= 1
                if count == 0:
                    end = len(pending)
            else:
                end = max(0, len(pending) - count)
            output = bytes(pending[:end])
            del pending[:end]
            if len(pending) > call.limits.max_file_bytes:
                raise FileSystemError("limit_exceeded", "head buffer exceeds max_file_bytes")
        if output:
            limit -= len(output)
            if limit < 0:
                raise FileSystemError("limit_exceeded", "max_output_bytes exceeded")
            await emit(output)


async def execute(command, call, stdin, emit, plan):
    engine, name = call.fs.engine, command.name
    paths = tuple("-" if path == "-" else str(RemePath.parse(path)) for path in plan.paths) or ("-",)
    if command.in_place:
        return await _sed_in_place(plan, paths, call)
    if name in ("wc", "md5sum", "sha256sum"):
        total = [0, 0, 0]
        for path in paths:
            run = engine.run(plan.kind, plan.configuration, call, source=source(path, call, stdin))
            digest = bytearray()
            async with aclosing(run.batches()) as batches:
                async for batch in batches:
                    digest.extend(batch.output)
                    for event in batch.events:
                        values = [event.lines, event.words, event.bytes]
                        total = [a + b for a, b in zip(total, values)]
                        flags = command.options
                        chosen = [str(value) for key, value in zip("lwc", values) if not flags or key in flags]
                        suffix = "" if not plan.paths else " " + path
                        await emit((" ".join(chosen) + suffix + "\n").encode())
            if name != "wc":
                await emit(bytes(digest) + b"  " + path.encode() + b"\n")
        if name == "wc" and len(paths) > 1:
            chosen = [str(value) for key, value in zip("lwc", total) if not command.options or key in command.options]
            await emit((" ".join(chosen) + " total\n").encode())
        return 0
    if name in ("head", "tail"):
        status = 0
        for index, path in enumerate(paths):
            if len(paths) > 1:
                await emit((("\n" if index else "") + f"==> {path} <==\n").encode())
            stream = source(path, call, stdin, text=plan.configuration["unit"] == "lines")
            if plan.mode in {"skip_bytes", "exclude_end"}:
                async with aclosing(stream):
                    await _slice_stream(plan, stream, emit, call)
                continue
            run = engine.run(plan.kind, plan.configuration, call, source=stream)
            async with aclosing(run.output()) as chunks:
                async for chunk in chunks:
                    await emit(chunk)
            status = run.status
        return status
    if plan.bindings:
        files = None if plan.mode == "generate" else named(plan.paths, call, stdin)
        return await run_bound_jq(plan, call, emit, files)
    if plan.mode == "generate":
        run = engine.run(plan.kind, plan.configuration, call)
    elif plan.mode == "files":
        run = engine.run(plan.kind, plan.configuration, call, files=named(plan.paths, call, stdin))
    elif plan.mode.startswith("multi"):
        sources = [source(path, call, stdin, text=plan.mode == "multi-text") for path in paths]
        run = engine.run(plan.kind, plan.configuration, call, sources=sources)
    else:
        run = engine.run(
            plan.kind, plan.configuration, call, source=joined(plan.paths, call, stdin, text=plan.mode == "text")
        )
    async with aclosing(run.output()) as chunks:
        async for chunk in chunks:
            await emit(chunk)
    return run.status


# GNU od -c in the C locale. One cell per byte, including UTF-8 continuation bytes.
_ESCAPES = {0: r"\0", 7: r"\a", 8: r"\b", 9: r"\t", 10: r"\n", 11: r"\v", 12: r"\f", 13: r"\r"}
_OD_CELLS = tuple((chr(b) if 32 <= b <= 126 else _ESCAPES.get(b, f"{b:03o}")).rjust(4).encode() for b in range(256))


async def od(command, call, stdin, emit, plan):
    offset, previous, repeated = 0, None, False
    pending = b""
    verbose = "v" in command.options
    async with aclosing(joined(command.operands, call, stdin)) as data:
        async for chunk in data:
            block = pending + chunk
            output = bytearray()
            end = len(block) // 16 * 16
            for start in range(0, end, 16):
                row = block[start : start + 16]
                if not verbose and row == previous:
                    if not repeated:
                        output.extend(b"*\n")
                    repeated = True
                else:
                    output.extend(f"{offset:07o}".encode() + b"".join(_OD_CELLS[b] for b in row) + b"\n")
                    previous, repeated = row, False
                offset += 16
                if len(output) >= 16384:
                    await emit(bytes(output))
                    output.clear()
            if output:
                await emit(bytes(output))
            pending = block[end:]
    if pending:
        await emit(f"{offset:07o}".encode() + b"".join(_OD_CELLS[b] for b in pending) + b"\n")
    await emit(f"{offset + len(pending):07o}\n".encode())
    return 0


def _visible_byte(byte):
    if byte == 10:
        return b"$\n"
    prefix = "M-" if byte >= 128 else ""
    byte &= 127
    if byte == 127:
        return (prefix + "^?").encode()
    return (prefix + ("^" + chr(byte + 64) if byte < 32 else chr(byte))).encode()


_VISIBLE_BYTES = tuple(map(_visible_byte, range(256)))


async def _show_all(data):
    async with aclosing(data):
        async for chunk in data:
            for offset in range(0, len(chunk), 16384):
                yield b"".join(_VISIBLE_BYTES[b] for b in chunk[offset : offset + 16384])


async def _cat_input(command, call, stdin, errors, batch):
    text = "A" not in command.options
    paths = command.operands
    if text and batch and len(paths) > 1 and not any(p.endswith("/") for p in paths):
        async with aclosing(joined_files(paths, call, stdin, errors)) as stream:
            async for chunk in stream:
                yield chunk
        return
    if not paths:
        async for chunk in stdin:
            yield chunk
        return
    async for path in checked_operands(command, ScopedFileOps(call), errors):
        async with aclosing(joined((path,), call, stdin, text=text, errors=errors)) as stream:
            async for chunk in stream:
                yield chunk


async def cat(command, call, stdin, emit, plan):
    with OperandErrors(call) as errors:
        data = _cat_input(command, call, stdin, errors, consumes_all(emit))
        if "A" in command.options:
            data = _show_all(data)
        if "n" in command.options:
            run = call.fs.engine.run(command.spec.native, {"number_mode": "all"}, call, source=data)
            data = run.output()
        async with aclosing(data):
            async for chunk in data:
                await emit(chunk)
    return 0


async def search(command, call, stdin, emit, plan):
    config, paths = plan.configuration, plan.paths
    opts, operation = command.options, call.fs.search
    selection = dict(globs=plan.globs, hidden="hidden" in opts)
    if "files" in opts:
        found = False
        async with aclosing(operation.candidates(paths or (call.fs.default_root,), call, **selection)) as entries:
            async for path, _ in entries:
                if "q" in opts:
                    return 0
                found = True
                await emit(str(path).encode() + (b"\0" if "0" in opts else b"\n"))
        return 0 if found else 1
    if command.name == "rg" and config["max_count"] == 0:
        return 1
    paths = paths or ((call.fs.default_root,) if command.name == "rg" else ("-",))
    recursive = command.name == "rg" or "r" in opts
    prefix = len(paths) > 1 or any(
        [(await ScopedFileOps(call).stat(path, navigation=True)).kind == "directory" for path in paths if path != "-"]
    )
    if "I" in opts or "h" in opts:
        prefix = False
    batch = consumes_all(emit) and not opts.keys() & {"q", "m", "l"}
    with OperandErrors(call, status=2) as errors:
        run = operation.run(config, paths, call, stdin, recursive=recursive, batch=batch, errors=errors, **selection)
        show_context = config["context_before"] or config["context_after"]
        previous = None
        async with aclosing(operation.events(run)) as events:
            async for event in events:
                if "q" in opts:
                    continue
                path = "<stdin>" if command.name == "rg" and event.path == "-" else event.path
                if hasattr(event, "selected_lines"):
                    if "l" in opts and event.selected_lines:
                        await emit(path.encode() + (b"\0" if "0" in opts else b"\n"))
                    elif "c" in opts:
                        if command.name == "rg" and not event.selected_lines and "include-zero" not in opts:
                            continue
                        label = path + ("\0" if "0" in opts else ":") if prefix else ""
                        count = event.matched_parts if config["only_matching"] else event.selected_lines
                        await emit((label + str(count) + "\n").encode())
                else:
                    if command.name == "grep" and config["only_matching"] and config["invert"]:
                        continue
                    if show_context:
                        if previous is not None and previous not in (
                            (event.path, event.line_number - 1),
                            (event.path, event.line_number),
                        ):
                            await emit(b"--\n")
                        previous = event.path, event.line_number
                    separator = "-" if event.__class__.__name__ == "RemeContextEvent" else ":"
                    label = path + ("\0" if "0" in opts else separator) if prefix and path != "-" else ""
                    if "n" in opts:
                        label += str(event.line_number) + separator
                    await emit((label + event.text + "\n").encode())
        if command.name == "grep" and "q" in opts and not run.status:
            # GNU grep -q reports a match even when another operand was missing.
            errors.first = None
    return run.status
