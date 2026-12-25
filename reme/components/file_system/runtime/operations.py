"""Shared text, mutation, and search operations for all tool entry points."""

import asyncio
from contextlib import aclosing
from functools import partial

from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError, WriteCondition
from ....schema.shell import MutationResult, ViewImageResult
from .files import ScopedFileOps
from .patterns import FileGlobs
from .text import text_files


def version_condition(version, *, require_writable=False):
    if version is None:
        raise FileSystemError("unsupported_operation", "this backend cannot safely update an existing file")
    return WriteCondition("version", version, require_writable=require_writable)


def patch_path(uri: str) -> RemePath:
    if uri.endswith("/"):
        raise FileSystemError("invalid_path", "Patch headers require a file URI without a trailing slash")
    return RemePath.parse(uri)


class Operations:
    def __init__(self, fs):
        self.fs = fs

    async def write_bytes(self, path, data, call, *, mode, expected_version=None):
        """Commit staged shell output and Python bytes under the same per-file lock."""
        if mode not in {"create", "replace", "append"} or mode == "create" and expected_version is not None:
            raise FileSystemError("invalid_arguments", "Invalid write mode or version")
        files = ScopedFileOps(call)
        path = call.scope.require(path, write=True)
        async with self.fs.mutation_guard(call, path), self.fs.storage.update_locks.setdefault(path, asyncio.Lock()):
            if mode == "replace":
                condition = (
                    version_condition(expected_version, require_writable=True)
                    if expected_version is not None
                    else WriteCondition(require_writable=True)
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
                condition = version_condition(previous.version, require_writable=True)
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

        # Direct and nested calls share the same source and destination checks.
        files = ScopedFileOps(call, patch=True)
        if len(request.patch.encode()) > call.limits.max_total_write_bytes:
            raise FileSystemError("limit_exceeded", "patch exceeds write budget")
        try:
            edits = await self.fs.engine.step(parse_patch, request.patch)
        except OSError as exc:
            raise FileSystemError("invalid_patch", str(exc)) from exc
        summary = call.scope.summary
        body_only = summary is not None
        if body_only:
            from ...index.markdown import split_patch_body, starts_frontmatter

        plan = []
        for edit in edits:
            source = patch_path(edit.path)
            target = patch_path(edit.destination) if edit.destination else source
            for path in (source, target):
                files.resolve(path, write=True)
                if body_only:
                    name = path.name.casefold()
                    if not name.endswith(".md"):
                        raise FileSystemError("invalid_patch", "Only Markdown notes are editable")
                    if path.parent == summary.parent and name == summary.name.casefold():
                        if path != summary or edit.kind != "update" or edit.destination:
                            raise FileSystemError("invalid_patch", "Only the body of SUMMARY.md can be updated")
            plan.append((edit, source, target))

        for edit, source, target in plan:
            if edit.kind == "delete":
                await files.unlink(source, version=version_condition((await files.stat(source)).version).version)
                continue
            before = await files.exists(target)
            condition = version_condition(before.version) if before else WriteCondition("missing")
            if body_only and before and (edit.kind == "add" or edit.destination):
                raise FileSystemError("invalid_patch", "Use *** Update File to edit an existing note in place")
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
                if body_only and source != summary:
                    prefix, original = split_patch_body(original)
            try:
                text = await self.fs.engine.step(edit.render, original)
            except OSError as exc:
                if body_only and not original.strip():
                    raise FileSystemError(
                        "invalid_patch",
                        "Empty Markdown body. Leave out the YAML and --- lines. Append only +lines like this:\n"
                        f"*** Begin Patch\n*** Update File: {source}\n@@\n+Your text\n*** End Patch",
                    ) from exc
                raise FileSystemError("invalid_patch", f"{source}: {exc}") from exc
            if body_only and starts_frontmatter(text):
                if target == summary:
                    raise FileSystemError("invalid_patch", "SUMMARY.md only accepts Markdown without frontmatter")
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

        data = await ScopedFileOps(call).read_image(request.path, call.scope.image_digest)
        try:
            preview = await self.fs.engine.step(partial(view_image_bytes, detail=request.detail), data)
        except (OSError, ValueError) as exc:
            raise FileSystemError("invalid_image", str(exc)) from exc
        call.check()
        return ViewImageResult(image_url=preview.image_url, width=preview.width, height=preview.height)


async def copy(files, info, target, *, recursive, depth=0):
    files.check_depth(depth)
    source = files.resolve(info.path)[0]
    target = files.resolve(target, write=True)[0]
    if source == target:
        raise FileSystemError("invalid_path", "cannot copy a file onto itself")
    if info.kind == "directory":
        if not recursive:
            raise FileSystemError("invalid_arguments", "recursive copy is required")
        if target.is_within(source):
            raise FileSystemError("invalid_arguments", "cannot copy a directory into itself")
        existing = await files.exists(target)
        if existing is None:
            await files.mkdir(target)
        elif existing.kind != "directory":
            raise FileSystemError("not_directory", f"cannot copy a directory over a file: {target}")
        async for child in files.iterdir(source):
            await copy(files, child, target.child(child.path.name), recursive=True, depth=depth + 1)
    else:
        condition = WriteCondition(require_writable=True, source_file_id=info.file_id)
        await files.write_bytes(target, files.read_bytes(source), condition=condition)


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

    async def files(self, paths, call, stdin=None, *, batch=False, **selection):
        checked = False
        async with aclosing(self.candidates(paths, call, **selection)) as candidates:
            async with aclosing(text_files(candidates, call, stdin, batch=batch)) as files:
                async for item in files:
                    checked = True
                    yield item
        if not checked:
            await call.write_stderr(b"No searchable text files. Check the directory and glob filters.\n")

    def run(self, configuration, paths, call, stdin=None, **selection):
        return self.fs.engine.run("search", configuration, call, files=self.files(paths, call, stdin, **selection))

    async def events(self, run):
        async with aclosing(run.batches()) as batches:
            async for batch in batches:
                for event in batch.events:
                    yield event
