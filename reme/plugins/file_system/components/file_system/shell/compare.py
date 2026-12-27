"""Recursive diff over an authorized tree. Text hunks stay in the native engine."""

from contextlib import aclosing
from fnmatch import fnmatchcase

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.runtime.files import ScopedFileOps
from reme.plugins.file_system.runtime.text import source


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


def _range(value):
    start, _, count = value[1:].partition(b",")
    length = int(count or b"1")
    if length > 1:
        start += b"," + str(int(start) + length - 1).encode()
    return start, length


async def _normal_diff(chunks, emit):
    """Render the engine's zero-context hunks in normal diff notation."""
    buf = bytearray()
    in_hunk = separator = False
    async for chunk in chunks:
        buf.extend(chunk)
        start = 0
        while (end := buf.find(b"\n", start)) >= 0:
            line = bytes(buf[start : end + 1])
            start = end + 1
            if line.startswith(b"@@ "):
                _, old, new, _ = line.split()
                left, removed = _range(old)
                right, added = _range(new)
                op = b"c" if removed and added else b"d" if removed else b"a"
                await emit(left + op + right + b"\n")
                in_hunk, separator = True, op == b"c"
            elif in_hunk:
                if separator and line.startswith(b"+"):
                    await emit(b"---\n")
                    separator = False
                prefix = {b"-": b"< ", b"+": b"> "}.get(line[:1])
                await emit(prefix + line[1:] if prefix else line)
        del buf[:start]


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
            if "u" in opts:
                async for chunk in chunks:
                    await emit(chunk)
            else:
                await _normal_diff(chunks, emit)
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
