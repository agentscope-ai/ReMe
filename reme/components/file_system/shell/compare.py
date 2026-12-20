"""Recursive diff over an authorized tree. Text hunks stay in the native engine."""

from contextlib import aclosing
from fnmatch import fnmatchcase

from ....schema.file_system import FileSystemError
from ..runtime.files import ScopedFileOps
from ..runtime.text import source


async def _different(left, right, limit):
    """Compare raw streams without assuming matching storage chunk boundaries."""
    a = b = b""
    while True:
        if not a:
            a = memoryview(await anext(left, b""))
        if not b:
            b = memoryview(await anext(right, b""))
        if not a or not b:
            return bool(a) != bool(b)
        size = min(len(a), len(b))
        limit -= 2 * size
        if limit < 0:
            raise FileSystemError("limit_exceeded", "max_diff_bytes exceeded")
        if a[:size] != b[:size]:
            return True
        a, b = a[size:], b[size:]


async def diff(command, call, stdin, emit, plan):
    files, opts = ScopedFileOps(call), command.options

    async def compare_files(left, right):
        paths = [str(left), str(right)]
        if "q" in opts:
            async with aclosing(source(left, call, stdin)) as a, aclosing(source(right, call, stdin)) as b:
                if not await _different(a, b, call.fs.engine.operation_limits["max_diff_bytes"]):
                    return 0
            await emit(f"Files {left} and {right} differ\n".encode())
            return 1
        run = call.fs.engine.run(
            plan.kind,
            {**plan.configuration, "labels": paths},
            call,
            sources=[source(path, call, stdin, text=True) for path in paths],
        )
        async with aclosing(run.output()) as chunks:
            async for chunk in chunks:
                await emit(chunk)
        return run.status

    async def children(root):
        return {
            entry.path.name: entry
            async for entry in files.iterdir(root)
            if not any(fnmatchcase(entry.path.name, pattern) for pattern in opts.get("x", ()))
        }

    async def compare_pair(left, right, depth):
        files.check_depth(depth)
        if left.kind != right.kind:
            await emit(f"File {left.path} is a {left.kind} while file {right.path} is a {right.kind}\n".encode())
            return 1
        if left.kind == "file":
            return await compare_files(left.path, right.path)
        a, b = await children(left.path), await children(right.path)
        status = 0
        for name in sorted(a.keys() | b.keys()):
            if name not in a or name not in b:
                directory = left.path if name in a else right.path
                await emit(f"Only in {directory}: {name}\n".encode())
                status = 1
            else:
                status |= await compare_pair(a[name], b[name], depth + 1)
        return status

    left, right = plan.paths
    if "r" in opts:
        return await compare_pair(await files.stat(left), await files.stat(right), 0)
    return await compare_files(left, right)
