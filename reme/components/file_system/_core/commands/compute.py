"""Native execution and result presentation, without Python algorithm fallbacks."""

from contextlib import aclosing

from ..files import ScopedFileOps
from ..text import utf8
from .native import native_plan


async def source(path, call, stdin, *, text=False):
    if path == "-" and stdin is not None:
        async for chunk in stdin:
            yield chunk
    else:
        data = ScopedFileOps(call).read_bytes(path)
        async with aclosing(utf8(data) if text else data) as chunks:
            async for chunk in chunks:
                yield chunk


async def joined(paths, call, stdin, *, text=False):
    for path in paths or ("-",):
        async with aclosing(source(path, call, stdin, text=text)) as chunks:
            async for chunk in chunks:
                yield chunk


async def named(paths, call, stdin):
    for path in paths or ("-",):
        yield path, source(path, call, stdin, text=True)


async def execute(command, call, stdin, emit):
    plan = native_plan(command)
    engine, name = call.fs.engine, command.name
    paths = plan.paths or ("-",)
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
    if name in ("head", "tail") and len(paths) > 1:
        status = 0
        for index, path in enumerate(paths):
            await emit((("\n" if index else "") + f"==> {path} <==\n").encode())
            run = engine.run(
                plan.kind, plan.configuration, call, source=source(path, call, stdin, text=plan.mode == "text")
            )
            async with aclosing(run.output()) as chunks:
                async for chunk in chunks:
                    await emit(chunk)
            status = run.status
        return status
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


async def cat(command, call, stdin, emit):
    data = joined(command.operands, call, stdin, text=True)
    if "n" in command.options:
        run = call.fs.engine.run("nl", {"number_mode": "all"}, call, source=data)
        data = run.output()
    async with aclosing(data):
        async for chunk in data:
            await emit(chunk)
    return 0


async def search(command, call, stdin, emit):
    from ..search import search_plan

    config, paths = search_plan(command)
    paths = paths or ((".",) if command.name == "rg" else ("-",))
    opts, operation = command.options, call.fs.search
    if "files" in opts:
        async for path in operation.paths(paths, call, globs=opts.get("g", ())):
            await emit(path.encode() + (b"\0" if "0" in opts else b"\n"))
        return 0
    recursive = command.name == "rg" or "r" in opts
    prefix = len(paths) > 1 or any(
        [(await ScopedFileOps(call).stat(path, navigation=True)).kind == "directory" for path in paths if path != "-"]
    )
    run = operation.run(config, paths, call, stdin, recursive=recursive, globs=opts.get("g", ()))
    async with aclosing(operation.events(run)) as events:
        async for event in events:
            if "q" in opts:
                continue
            if hasattr(event, "selected_lines"):
                if "l" in opts and event.selected_lines:
                    await emit(event.path.encode() + (b"\0" if "0" in opts else b"\n"))
                elif "c" in opts and "q" not in opts:
                    label = event.path + ("\0" if "0" in opts else ":") if prefix else ""
                    await emit((label + str(event.selected_lines) + "\n").encode())
            else:
                separator = "-" if event.__class__.__name__ == "RemeContextEvent" else ":"
                label = event.path + ("\0" if "0" in opts else separator) if prefix and event.path != "-" else ""
                if "n" in opts:
                    label += str(event.line_number) + separator
                await emit((label + event.text + "\n").encode())
    return run.status
