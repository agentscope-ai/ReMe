"""Explicit typed RPC bindings that reuse the parent invocation's operations."""

import fnmatch
import posixpath
import secrets
from dataclasses import asdict
from contextlib import aclosing

from pydantic import Field

from ....schema.file_system import FileSystemError
from ....schema.shell import EditRequest, PositiveInt, ReadRequest, StrictModel, WriteRequest
from .commands.files import _copy, _remove
from .commands.compute import source
from .files import ScopedFileOps


class PathRequest(StrictModel):
    path: str


class BrowseRequest(StrictModel):
    path: str = "."
    hidden: bool = False
    depth: int | None = Field(default=None, strict=True, ge=0)
    pattern: str = "*"
    kind: str | None = None


class DirectoryRequest(PathRequest):
    parents: bool = False


class TransferRequest(StrictModel):
    src: str
    dst: str
    recursive: bool = False
    overwrite: bool = False


class RemoveRequest(PathRequest):
    recursive: bool = False
    force: bool = False


class SelectRequest(PathRequest):
    n: int = Field(default=10, strict=True, ge=0)
    unit: str = "lines"
    from_start: bool = False


class DiffRequest(StrictModel):
    left: str
    right: str


class SearchRequest(StrictModel):
    pattern: str = ""
    paths: list[str] | None = None
    fixed: bool = False
    globs: list[str] | None = None
    limit: PositiveInt = Field(default=100, le=1000)
    cursor: str | None = None


MODELS = {
    "read": ReadRequest,
    "write": WriteRequest,
    "edit": EditRequest,
    "rg": SearchRequest,
    "stat": PathRequest,
    "ls": BrowseRequest,
    "find": BrowseRequest,
    "tree": BrowseRequest,
    "mkdir": DirectoryRequest,
    "cp": TransferRequest,
    "mv": TransferRequest,
    "rm": RemoveRequest,
    "head": SelectRequest,
    "tail": SelectRequest,
    "diff": DiffRequest,
}


class SearchCursor:
    def __init__(self, events):
        self.events, self.pending = events, None

    async def _match(self):
        async for event in self.events:
            if hasattr(event, "line_number"):
                return dict(path=event.path, line_number=event.line_number, text=event.text)
        return None

    async def page(self, limit):
        result = []
        if self.pending is not None:
            result.append(self.pending)
            self.pending = None
        while len(result) < limit:
            match = await self._match()
            if match is None:
                return result, False
            result.append(match)
        self.pending = await self._match()
        return result, self.pending is not None

    async def aclose(self):
        await self.events.aclose()


class RemeBridge:
    def __init__(self, call):
        self.call, self.fs = call, call.fs
        upper = frozenset(self.fs.python_config.exposed_ops)
        if not upper <= MODELS.keys():
            raise FileSystemError("invalid_config", "python.exposed_ops contains an unknown operation")
        self.allowed = upper if call.scope.ops is None else upper & call.scope.ops

    async def invoke(self, method, payload):
        call = self.call
        call.check()
        call.consume("rpc_calls", maximum=self.fs.python_config.max_rpc_calls)
        if method not in self.allowed:
            raise FileSystemError("permission_denied", "operation is not exposed to this Python call")
        request = MODELS[method].model_validate(payload)
        if method in ("read", "write", "edit"):
            return (await getattr(self.fs.operations, method)(request, call)).model_dump(mode="json")
        files = ScopedFileOps(call)
        if method == "stat":
            return asdict(await files.stat(request.path))
        if method in ("ls", "find", "tree"):
            if request.kind not in (None, "file", "directory"):
                raise FileSystemError("invalid_arguments", "invalid file kind")
            entries = (
                files.iterdir(request.path, hidden=request.hidden)
                if method == "ls"
                else files.walk(request.path, hidden=request.hidden, maxdepth=request.depth)
            )
            async with aclosing(entries):
                return [
                    asdict(info)
                    async for info in entries
                    if (request.hidden or not posixpath.basename(info.path).startswith("."))
                    and fnmatch.fnmatchcase(posixpath.basename(info.path), request.pattern)
                    and (request.kind is None or request.kind == info.kind)
                ]
        if method == "mkdir":
            receipt = await files.mkdir(request.path, parents=request.parents)
        elif method in ("cp", "mv"):
            destination = await files.exists(request.dst)
            target = (
                posixpath.join(request.dst, posixpath.basename(request.src))
                if (destination is not None and destination.kind == "directory")
                else request.dst
            )
            if method == "cp":
                await _copy(files, request.src, target, recursive=request.recursive, overwrite=request.overwrite)
                return dict(changed_paths=list(call.changed_paths))
            receipt = await files.rename(request.src, target, overwrite=request.overwrite)
        elif method == "rm":
            try:
                await _remove(files, request.path, request.recursive)
            except FileSystemError as exc:
                if not request.force or exc.code != "not_found":
                    raise
            return dict(changed_paths=list(call.changed_paths))
        elif method == "rg":
            key = request.cursor or secrets.token_urlsafe(24)
            cursor = call.cursors.get(key)
            if request.cursor is not None and cursor is None:
                raise FileSystemError("invalid_cursor", "unknown or expired search cursor")
            if cursor is None:
                run = self.fs.search.run(
                    dict(pattern=request.pattern, fixed=request.fixed),
                    request.paths or ["."],
                    call,
                    globs=request.globs or (),
                )
                cursor = SearchCursor(self.fs.search.events(run))
                call.cursors[key] = cursor
            matches, more = await cursor.page(request.limit)
            if not more:
                await cursor.aclose()
                call.cursors.pop(key, None)
            return dict(matches=matches, truncated=more, next_cursor=key if more else None)
        elif method in ("head", "tail", "diff"):
            if method == "diff":
                paths = (request.left, request.right)
                run = self.fs.engine.run(
                    "diff",
                    dict(labels=list(paths)),
                    call,
                    sources=[source(path, call, None, text=True) for path in paths],
                )
            else:
                run = self.fs.engine.run(
                    method,
                    dict(count=request.n, unit=request.unit, from_start=request.from_start),
                    call,
                    source=source(request.path, call, None, text=request.unit == "lines"),
                )
            data = bytearray()
            truncated = False
            async with aclosing(run.output()) as chunks:
                async for chunk in chunks:
                    remaining = call.limits.max_output_bytes - len(data)
                    data.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        truncated = True
                        break
            return dict(content=data.decode("utf-8", errors="replace"), truncated=truncated, exit_code=run.status)
        else:
            raise FileSystemError("invalid_method", "unknown RPC method")
        return asdict(receipt)
