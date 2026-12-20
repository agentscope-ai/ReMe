"""Single-pass, invocation-local sources for the WASI file helpers."""

from contextlib import AsyncExitStack, aclosing
from fnmatch import fnmatchcase

from pydantic_core import to_json

from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError
from ..runtime.files import ScopedFileOps
from ..runtime.text import utf8
from ..shell.compute import search_plan


async def find_entries(call, path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False):
    files = ScopedFileOps(call)
    async with aclosing(files.walk(path, hidden=hidden, maxdepth=max_depth)) as entries:
        async for info in entries:
            if fnmatchcase(info.path.name, name) and kind in (None, info.kind):
                yield info.as_dict()


async def grep_matches(call, path="remefs://", *, pattern, glob=None, literal=False, ignore_case=False):
    # The guest has no search stdin. Only a workspace path can select the input.
    path = str(RemePath.parse(path))
    if not isinstance(pattern, str) or (glob is not None and not isinstance(glob, str)):
        raise FileSystemError("invalid_arguments", "pattern and glob must be strings")
    args = [*(["-F"] if literal else []), *(["-i"] if ignore_case else []), "-e", pattern, "--", path]
    plan = search_plan(call.fs.registry.parse("rg", args, call.scope))
    search = call.fs.search
    run = search.run(plan.configuration, plan.paths, call, globs=[glob] if glob else ())
    async with aclosing(search.events(run)) as events:
        async for event in events:
            if hasattr(event, "line_number"):
                yield {"path": event.path, "line": event.line_number, "text": event.text}


async def text_lines(call, path, *, keepends=False):
    """Decode once, preserving LF and CRLF even across storage chunk boundaries."""
    if not isinstance(keepends, bool):
        raise FileSystemError("invalid_arguments", "keepends must be a boolean")
    pending = bytearray()
    async with aclosing(utf8(ScopedFileOps(call).read_bytes(path))) as chunks:
        async for chunk in chunks:
            parts = chunk.split(b"\n")
            for index, part in enumerate(parts):
                pending.extend(part)
                if len(pending) > call.fs.engine.operation_limits["max_record_bytes"]:
                    raise FileSystemError("limit_exceeded", "max_record_bytes exceeded")
                if index < len(parts) - 1:
                    line = pending.decode()
                    pending.clear()
                    yield line + "\n" if keepends else line.removesuffix("\r")
        if pending:
            yield pending.decode()


SOURCES = {"iter_find": find_entries, "iter_grep": grep_matches, "iter_lines": text_lines}


async def _pages(source, page_size):
    """Stop at a row or byte boundary, without opening the next file for lookahead."""
    async with aclosing(source):
        page, size = [], 0
        async for item in source:
            page.append(item)
            size += len(to_json(item)) + 1
            if len(page) >= page_size or size >= 256 * 1024:
                yield page, False
                page, size = [], 0
        yield page, True


class PythonIterators:
    """Handles live only inside one bridge and are bound to the granted method."""

    def __init__(self, call):
        self.call = call
        self.active = {}
        self.serial = 0

    async def request(self, method, *, cursor=None, close=False, **options):
        if cursor is None:
            size = options.pop("page_size", None)
            if close or type(size) is not int or not 1 <= size <= 8192:
                raise FileSystemError("invalid_arguments", "page_size must be an integer from 1 to 8192")
            if len(self.active) >= self.call.fs.engine.max_streams:
                raise FileSystemError("busy", "Too many open iterators. Close an iterator before opening another.")
            stream = _pages(SOURCES[method](self.call, **options), size)
            self.serial += 1
            cursor = self.serial
        else:
            if type(cursor) is not int or options or (method, cursor) not in self.active:
                raise FileSystemError("invalid_arguments", "Invalid iterator cursor")
            stream = self.active.pop((method, cursor))
        try:
            if close:
                return None
            items, done = await anext(stream)
            if not done:
                self.active[method, cursor] = stream
            return {"items": items, "cursor": None if done else cursor}
        finally:
            if (method, cursor) not in self.active:
                await stream.aclose()

    async def aclose(self):
        async with AsyncExitStack() as stack:
            for stream in self.active.values():
                stack.push_async_callback(stream.aclose)
            self.active.clear()
