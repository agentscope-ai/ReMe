"""Shared text, mutation, and search operations for all tool entry points."""

import asyncio
from contextlib import aclosing
from functools import partial

from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError, WriteCondition
from ....schema.shell import MutationResult, ReadResult, ViewImageResult
from .files import ScopedFileOps
from .patterns import FileGlobs
from .text import append_text, snapshot, utf8


def mutation_result(receipt):
    return MutationResult(changed_paths=list(receipt.changed_paths), version=receipt.version, atomic=receipt.atomic)


def version_condition(version):
    if version is None:
        raise FileSystemError("unsupported_operation", "this backend cannot safely update an existing file")
    return WriteCondition("version", version)


class Operations:
    def __init__(self, fs):
        self.fs = fs

    async def write_bytes(self, path, data, call, *, mode, expected_version=None):
        """Commit staged shell output and Python bytes under the same per-file lock."""
        if mode not in {"create", "replace", "append"} or mode == "create" and expected_version is not None:
            raise FileSystemError("invalid_arguments", "Invalid write mode or version")
        files = ScopedFileOps(call)
        path = call.scope.require(path, write=True)
        async with self.fs.storage.update_locks.setdefault(path, asyncio.Lock()):
            if mode == "replace":
                condition = (
                    WriteCondition("version", expected_version) if expected_version is not None else WriteCondition()
                )
                return await files.write_bytes(path, data, condition=condition)
            if mode == "create":
                return await files.write_bytes(path, data, condition=WriteCondition("missing"))
            previous = await files.exists(path)
            if expected_version is not None and (previous is None or previous.version != expected_version):
                raise FileSystemError("file_conflict", f"file version changed: {path}")
            if previous is None:
                condition = WriteCondition("missing")
            else:
                condition = version_condition(previous.version)
                if (previous.size or 0) + len(data) > call.limits.max_file_bytes:
                    raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
                if self.fs.storage.capabilities.native_append and previous.size is not None:
                    call.consume("max_total_read_bytes", previous.size)
                    call.consume("max_total_write_bytes", previous.size + len(data))
                    return await files.mutate(path, "append_bytes", data, condition=condition)

                async def combined():
                    async with aclosing(files.read_bytes(path)) as source:
                        async for chunk in source:
                            yield chunk
                    yield data

                return await files.write_bytes(path, combined(), condition=condition)
            return await files.write_bytes(path, data, condition=condition)

    async def apply_patch(self, request, call):
        from reme_engine import parse_patch

        files = ScopedFileOps(call)
        if len(request.patch.encode()) > call.limits.max_total_write_bytes:
            raise FileSystemError("limit_exceeded", "patch exceeds write budget")
        try:
            edits = await self.fs.engine.step(parse_patch, request.patch)
        except OSError as exc:
            raise FileSystemError("invalid_patch", str(exc)) from exc
        body_only = call.scope.patch_body_only
        if body_only:
            from ...index.markdown import split_patch_body, starts_frontmatter

        plan = []
        for edit in edits:
            source = RemePath.from_relative(edit.path)
            target = RemePath.from_relative(edit.destination) if edit.destination else source
            for path in (source, target):
                files.resolve(path, write=True)
            if body_only and (edit.kind == "delete" or edit.destination or not source.name.lower().endswith(".md")):
                raise FileSystemError("invalid_patch", "Only update Markdown bodies or add new Markdown details")
            plan.append((edit, source, target))

        for edit, source, target in plan:
            if edit.kind == "delete":
                await files.unlink(source, version=version_condition((await files.stat(source)).version).version)
                continue
            before = await files.exists(target)
            condition = version_condition(before.version) if before else WriteCondition("missing")
            if body_only and edit.kind == "add" and (before or target.name == "OVERVIEW.md"):
                raise FileSystemError("invalid_patch", "Use *** Update File for existing notes and overviews")
            original = prefix = ""
            if edit.kind == "update":
                blob = await files.read_blob(source)
                try:
                    original = blob.data.decode("utf-8")
                except UnicodeError as exc:
                    raise FileSystemError("invalid_encoding", f"patch requires UTF-8: {source}") from exc
                source_condition = version_condition(blob.version)
                if target == source:
                    condition = source_condition
                if body_only:
                    prefix, original = split_patch_body(original)
            try:
                text = await self.fs.engine.step(edit.render, original)
            except OSError as exc:
                if body_only and not original.strip():
                    raise FileSystemError(
                        "invalid_patch",
                        "Empty Markdown body. Leave out the YAML and --- lines. Append only +lines like this:\n"
                        f"*** Begin Patch\n*** Update File: {edit.path}\n@@\n+Your text\n*** End Patch",
                    ) from exc
                raise FileSystemError("invalid_patch", f"{source}: {exc}") from exc
            if body_only and starts_frontmatter(text):
                raise FileSystemError(
                    "invalid_patch", "Omit the YAML header. Use reme_update_frontmatter for metadata."
                )
            if not target.parent.is_root and await files.exists(target.parent, navigation=True) is None:
                await files.mkdir(target.parent, parents=True)
            await files.write_bytes(target, (prefix + text).encode(), condition=condition)
            if source != target:
                await files.unlink(source, version=source_condition.version)
        return MutationResult(changed_paths=list(call.changed_paths), atomic=False)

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
        async with self.fs.storage.update_locks.setdefault(path, asyncio.Lock()):
            if request.mode == "append":
                previous = await files.exists(path)
                if previous is not None:
                    if request.expected_version is not None and request.expected_version != previous.version:
                        raise FileSystemError("file_conflict", f"file version changed: {path}")
                    receipt = await append_text(
                        files, path, request.content, previous, version_condition(previous.version)
                    )
                    return mutation_result(receipt)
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
        async with self.fs.storage.update_locks.setdefault(path, asyncio.Lock()):
            doc = await snapshot(files, path)
            if request.expected_version is not None and request.expected_version != doc.version:
                raise FileSystemError("file_conflict", f"file version changed: {path}")
            found = doc.text.count(request.old)
            wanted = request.count if request.count is not None else 1
            if found == 0 or not request.replace_all and found != wanted:
                raise FileSystemError("match_count", f"expected {wanted} matches, found {found}")
            receipt = await files.write_bytes(
                path, doc.encode(doc.text.replace(request.old, request.new)), condition=version_condition(doc.version)
            )
            return mutation_result(receipt)


async def copy(files, info, target, *, recursive, overwrite, depth=0):
    files.check_depth(depth)
    source = files.resolve(info.path)[0]
    target = files.resolve(target, write=True)[0]
    if info.kind == "directory":
        if not recursive:
            raise FileSystemError("invalid_arguments", "recursive copy is required")
        if target.is_within(source):
            raise FileSystemError("invalid_arguments", "cannot copy a directory into itself")
        if await files.exists(target) is not None:
            raise FileSystemError("already_exists", f"target already exists: {target}")
        await files.mkdir(target)
        async for child in files.iterdir(source):
            await copy(
                files, child, target.child(child.path.name), recursive=True, overwrite=overwrite, depth=depth + 1
            )
    else:
        await files.write_bytes(
            target, files.read_bytes(source), condition=WriteCondition() if overwrite else WriteCondition("missing")
        )


async def remove(files, info, recursive, *, depth=0):
    files.check_depth(depth)
    path = files.resolve(info.path, write=True)[0]
    files.protect_root(path)
    if info.kind == "directory":
        if not recursive:
            raise FileSystemError("invalid_arguments", "recursive removal is required")
        async for child in files.iterdir(path):
            await remove(files, child, recursive, depth=depth + 1)
        await files.rmdir(path)
    else:
        await files.unlink(path, version=info.version)


async def _prefixed(first, stream):
    if first is not None:
        yield first
    async for chunk in stream:
        yield chunk


class SearchOperation:
    def __init__(self, fs):
        self.fs = fs

    async def candidates(self, paths, call, *, recursive=True, globs=(), hidden=False):
        files = ScopedFileOps(call)
        rules = globs if isinstance(globs, FileGlobs) else FileGlobs(globs)
        seen = set()
        for path in paths:
            if path == "-":
                yield "-", False
                continue
            info = await files.stat(path, navigation=True)
            if info.kind != "directory":
                if info.path not in seen:
                    seen.add(info.path)
                    yield info.path, False
                continue
            if not recursive:
                raise FileSystemError("invalid_arguments", f"directory requires recursive search: {path}")
            # A positive file glob may select a dotfile without entering hidden directories.
            walk = files.walk(path, hidden=hidden, hidden_files=rules.has_includes)
            async with aclosing(walk) as entries:
                async for entry in entries:
                    if entry.kind == "file" and entry.path not in seen and rules.matches(entry.path):
                        seen.add(entry.path)
                        yield entry.path, True

    async def files(self, paths, call, stdin=None, **selection):
        view = ScopedFileOps(call)
        checked = False
        async with aclosing(self.candidates(paths, call, **selection)) as candidates:
            async for path, discovered in candidates:
                if path == "-":
                    checked = True
                    yield "-", stdin
                    continue
                # Probe before begin_file so skipped binaries do not produce count or context events.
                metadata = {}
                async with aclosing(utf8(view.read_bytes(path), metadata=metadata, skip_binary=discovered)) as stream:
                    first = await anext(stream, None)
                    if metadata.get("binary"):
                        continue
                    checked = True
                    yield str(path), _prefixed(first, stream)
        if not checked:
            await call.write_stderr(b"No searchable text files. Check the directory and glob filters.\n")

    def run(self, configuration, paths, call, stdin=None, **selection):
        return self.fs.engine.run("search", configuration, call, files=self.files(paths, call, stdin, **selection))

    async def events(self, run):
        async with aclosing(run.batches()) as batches:
            async for batch in batches:
                for event in batch.events:
                    yield event
