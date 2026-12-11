"""Shared typed read/write/edit operations; no shell parsing or transport code."""

import asyncio
from functools import partial
from weakref import WeakValueDictionary
from contextlib import aclosing

from ....schema.file_system import FileSystemError, WriteCondition
from ....schema.shell import MutationResult, ReadResult, ViewImageResult
from .files import ScopedFileOps
from .text import snapshot, utf8


def mutation_result(receipt):
    return MutationResult(changed_paths=list(receipt.changed_paths), version=receipt.version, atomic=receipt.atomic)


class Operations:
    def __init__(self, fs):
        self.fs = fs
        self.locks = WeakValueDictionary()

    async def append_bytes(self, path, data, call):
        files = ScopedFileOps(call)
        path = call.scope.require(path, write=True)
        async with self.locks.setdefault(path, asyncio.Lock()):
            previous = await files.exists(path)
            if previous is None:
                condition = WriteCondition("missing")
            else:
                data = await files.collect(path) + data
                condition = WriteCondition("version", previous.version)
            return await files.write_bytes(path, data, condition=condition)

    async def view_image(self, request, call):
        from reme_engine import view_image_bytes

        data = await ScopedFileOps(call).collect(request.path)
        try:
            preview = await self.fs.engine.step(partial(view_image_bytes, detail=request.detail), data)
        except OSError as exc:
            raise FileSystemError("invalid_image", str(exc)) from exc
        call.check()
        return ViewImageResult(image_url=preview.image_url, width=preview.width, height=preview.height)

    async def read(self, request, call):
        files = ScopedFileOps(call)
        before = await files.stat(request.path)
        metadata = {}
        source = utf8(files.read_bytes(request.path), metadata=metadata)
        run = self.fs.engine.run(
            "line_select", {"start": request.start_line, "end": request.end_line}, call, source=source
        )
        output = bytearray()
        truncated = False
        async with aclosing(run.output()) as chunks:
            async for chunk in chunks:
                remaining = call.limits.max_output_bytes - len(output)
                output.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    truncated = True
                    break
        after = await files.stat(request.path)
        if before.version != after.version:
            raise FileSystemError("file_conflict", f"file changed while reading: {request.path}")
        return ReadResult(
            path=before.path,
            content=output.decode("utf-8", errors="ignore"),
            encoding=metadata.get("encoding", "utf-8"),
            version=before.version,
            truncated=truncated,
        )

    async def write(self, request, call):
        files = ScopedFileOps(call)
        path = call.scope.require(request.path, write=True)
        async with self.locks.setdefault(path, asyncio.Lock()):
            if request.mode == "append":
                previous = await files.exists(path)
                if previous is not None:
                    doc = await snapshot(files, path)
                    if request.expected_version is not None and request.expected_version != doc.version:
                        raise FileSystemError("file_conflict", f"file version changed: {path}")
                    data = doc.encode(doc.text + request.content)
                    condition = WriteCondition("version", doc.version)
                else:
                    if request.expected_version is not None:
                        raise FileSystemError("file_conflict", f"file version changed: {path}")
                    data, condition = request.content.encode(), WriteCondition("missing")
            else:
                data = request.content.encode("utf-8")
                condition = (
                    WriteCondition("missing")
                    if request.mode == "create"
                    else (
                        WriteCondition("version", request.expected_version)
                        if request.expected_version is not None
                        else WriteCondition()
                    )
                )
                if request.mode == "create" and request.expected_version is not None:
                    raise FileSystemError("invalid_request", "create does not accept expected_version")
            return mutation_result(await files.write_bytes(path, data, condition=condition))

    async def edit(self, request, call):
        files = ScopedFileOps(call)
        path = call.scope.require(request.path, write=True)
        async with self.locks.setdefault(path, asyncio.Lock()):
            doc = await snapshot(files, path)
            if request.expected_version is not None and request.expected_version != doc.version:
                raise FileSystemError("file_conflict", f"file version changed: {path}")
            found = doc.text.count(request.old)
            wanted = request.count if request.count is not None else 1
            if found == 0 or not request.replace_all and found != wanted:
                raise FileSystemError("match_count", f"expected {wanted} matches, found {found}")
            receipt = await files.write_bytes(
                path,
                doc.encode(doc.text.replace(request.old, request.new)),
                condition=WriteCondition("version", doc.version),
            )
            return mutation_result(receipt)
