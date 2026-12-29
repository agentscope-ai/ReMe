"""Authorized file view over one component and its protected storage primitives."""

import asyncio
from contextlib import aclosing
from dataclasses import replace
from hashlib import sha256

from reme.core.schema.file_path import BackendPath, RemePath, portable_filename_key
from reme.core.schema.file_system_error import FileSystemError, UnsupportedFileType
from reme.plugins.file_system.schema import FileBlob, MutationReceipt
from reme.plugins.file_system.schema.storage import (
    MUTATION_KINDS,
    FileStat,
    UnsupportedEntry,
    WriteCondition,
    listed_child,
)

SMALL_FILE_COUNT = 32
SMALL_FILE_BYTES = 65536


class _StorageStream:
    """Close a storage iterator once, even if the file session ends first."""

    def __init__(self, stream, closers=None):
        self.stream = stream
        self.closers = closers
        self.close = getattr(stream, "aclose", None)

    async def __aenter__(self):
        if self.close is not None and self.closers is not None:
            self.closers[id(self.stream)] = self.close
        return self.stream

    async def __aexit__(self, *exc):
        close = self.close if self.closers is None else self.closers.pop(id(self.stream), None)
        if close is not None:
            await close()


class ReadOnlyTree:
    """Serve pinned directories alongside ordinary storage under the same file grants."""

    def __init__(self, storage, trees, *, sources=None):
        self.storage = storage
        self._sources = {root: tuple(paths) for root, paths in (sources or {}).items()}
        self._trees = {root: dict(blobs) for root, blobs in trees.items()}
        self.roots = frozenset(BackendPath(root.parts) for root in trees)
        self.entries = {}
        self.contents = {}
        for root, blobs in trees.items():
            for path, blob in blobs.items():
                if not path.is_within(root) or path == root:
                    raise ValueError(f"Invalid snapshot path: {path}")
                key = BackendPath(path.parts)
                self.contents[key] = blob.data
                self.entries[key] = replace(blob.stat, path=key)
                for depth in range(len(root.parts), len(key.parts)):
                    parent = BackendPath(key.parts[:depth])
                    self.entries[parent] = FileStat(parent, "directory")

    def for_scope(self, scope):
        """Hide copies of unreadable sources while keeping independent directories pinned."""
        blocked = {root for root, paths in self._sources.items() if any(not scope.allows(path) for path in paths)}
        if not blocked:
            return self
        trees = {root: {} if root in blocked else blobs for root, blobs in self._trees.items()}
        return ReadOnlyTree(self.storage, trees, sources=self._sources)

    def overlaps(self, path):
        """Protect pinned entries and their ancestors even on case-insensitive storage."""
        parts = tuple(map(portable_filename_key, path.parts))
        for root in self.roots:
            depth = min(len(parts), len(root.parts))
            if parts[:depth] == tuple(map(portable_filename_key, root.parts[:depth])):
                return True
        return False

    def _contains(self, path):
        return any(path.parts[: len(root.parts)] == root.parts for root in self.roots)

    async def stat(self, path):
        if not self._contains(path):
            return await self.storage.stat(path)
        if path not in self.entries:
            raise FileSystemError("not_found", "Missing snapshot entry")
        return self.entries[path]

    async def iterdir(self, path):
        if not self._contains(path):
            async with _StorageStream(self.storage.iterdir(path)) as children:
                async for child in children:
                    if isinstance(child, UnsupportedEntry) or child.path not in self.roots:
                        yield child
        elif (await self.stat(path)).kind != "directory":
            raise FileSystemError("not_directory", "Expected a directory")
        for key, info in self.entries.items():
            if key.parts[:-1] == path.parts:
                yield info

    async def read_bytes(self, path):
        if not self._contains(path):
            async with _StorageStream(self.storage.read_bytes(path)) as chunks:
                async for chunk in chunks:
                    yield chunk
        elif (await self.stat(path)).kind == "file":
            yield self.contents[path]
        else:
            raise FileSystemError("is_directory", "Expected a file")

    async def read_small_files(self, paths, **limits):
        # Mixed groups use the regular streaming path so no read bypasses the snapshot.
        if any(self._contains(path) for path in paths):
            return []
        return await self.storage.read_small_files(paths, **limits)


class ScopedFileOps:
    def __init__(self, call):
        self.call, self.fs, self.scope = call, call.fs, call.scope
        if self.scope.snapshot and self.scope.snapshot.storage is not self.fs.storage:
            raise FileSystemError("invalid_scope", "snapshot belongs to a different storage")
        self.reader = self.scope.snapshot or self.fs.storage

    def resolve(self, raw, *, write=False, navigation=False):
        self.call.check()
        path = self.scope.require(raw, write=write, navigation=navigation)
        if write and self.fs.read_only:
            raise FileSystemError("permission_denied", f"filesystem is read-only: {path}")
        return path, BackendPath(path.parts)

    def capabilities(self, path):
        self.resolve(path, navigation=True)
        return self.fs.storage.capabilities

    def _bind(self, relative):
        if not isinstance(relative, BackendPath):
            raise FileSystemError("storage_protocol", "storage returned an invalid path")
        return RemePath(relative.parts)

    def _error(self, exc, path):
        details = dict(exc.details)
        if "changed_paths" in details:
            details["changed_paths"] = [self._bind(item) for item in details["changed_paths"]]
        message = {"file_conflict": "file changed", "already_exists": "file already exists"}.get(
            exc.code, exc.code.replace("_", " ")
        )
        error = UnsupportedFileType if isinstance(exc, UnsupportedFileType) else FileSystemError
        return error(exc.code, f"{message}: {path}", **details)

    def _info(self, info, path=None):
        if path is None:
            path = self._bind(info.path)
        if not self.scope.allows(path):
            return FileStat(path, info.kind)
        return replace(info, path=path)

    async def stat(self, raw, *, navigation=False):
        path, relative = self.resolve(raw, navigation=navigation)
        try:
            info = await self.reader.stat(relative)
        except FileSystemError as exc:
            raise self._error(exc, path) from None
        if info.path != relative:
            raise FileSystemError("storage_protocol", "stat returned a different path")
        return self._info(info)

    async def exists(self, path, *, navigation=False):
        try:
            return await self.stat(path, navigation=navigation)
        except FileSystemError as exc:
            if exc.code != "not_found":
                raise
            return None

    @staticmethod
    def _listed_child(parent, info):
        if isinstance(info, UnsupportedEntry):
            return info
        path = info.path
        if not isinstance(path, BackendPath) or path.is_root or path.parts[:-1] != parent.parts:
            raise FileSystemError("storage_protocol", "directory returned a non-child path")
        return listed_child(parent, path.parts[-1])

    async def iterdir(self, raw, *, hidden=True, hidden_files=False, maintenance=False, skip_unsupported=False):
        path, relative = self.resolve(raw, navigation=True)
        skip = maintenance and skip_unsupported
        skipped, examples = 0, []
        try:
            async with _StorageStream(self.reader.iterdir(relative), self.call.stream_closers) as entries:
                seen = 0
                async for info in entries:
                    if maintenance:
                        seen += 1
                        if seen % 128 == 0:
                            await asyncio.sleep(0)
                        self.call.check()
                    else:
                        self.call.consume("max_entries")
                    child = self._listed_child(path, info)
                    if isinstance(child, UnsupportedEntry):
                        if not skip:
                            raise FileSystemError("invalid_path", child.reason)
                        # Navigation alone does not grant access to sibling names.
                        if any(grant.recursive and grant.covers(path) for grant in self.scope.read_paths):
                            skipped += 1
                            if len(examples) < 3:
                                examples.append(f"{child.name!r} ({child.reason!r})")
                        continue
                    if not hidden and child.name.startswith(".") and not (hidden_files and info.kind == "file"):
                        continue
                    if not self.scope.allows(child, navigation=True):
                        continue
                    if info.kind not in ("file", "directory"):
                        if skip:
                            self.fs.logger.warning(f"Skipping unsupported {info.kind} entry: {child}")
                            continue
                        raise FileSystemError("invalid_path", f"symlinks and special files are not allowed: {child}")
                    yield self._info(info, child)
                if skipped:
                    self.fs.logger.warning(f"Skipped {skipped} unsupported names in {path}: {', '.join(examples)}")
        except FileSystemError as exc:
            raise self._error(exc, path) from None

    async def walk(self, path=None, *, hidden=False, hidden_files=False, maxdepth=None, depth=0):
        path = self.fs.default_root if path is None else path
        info = await self.stat(path, navigation=True)
        async with aclosing(self._walk(info, hidden, hidden_files, maxdepth, depth)) as entries:
            async for item in entries:
                yield item

    def check_depth(self, depth):
        if depth > self.call.limits.max_depth:
            raise FileSystemError("limit_exceeded", "max_depth exceeded")

    async def _walk(self, info, hidden, hidden_files, maxdepth, depth):
        self.check_depth(depth)
        if self.scope.allows(info.path):
            yield info
        if info.kind == "directory" and (maxdepth is None or depth < maxdepth):
            async with aclosing(self.iterdir(info.path, hidden=hidden, hidden_files=hidden_files)) as children:
                async for child in children:
                    if child.kind == "file":
                        self.check_depth(depth + 1)
                        if self.scope.allows(child.path):
                            yield child
                        continue
                    async with aclosing(self._walk(child, hidden, hidden_files, maxdepth, depth + 1)) as entries:
                        async for entry in entries:
                            yield entry

    async def read_bytes(self, raw):
        path, relative = self.resolve(raw)
        self.call.consume("max_visited_files")
        size = 0
        try:
            async with _StorageStream(self.reader.read_bytes(relative), self.call.stream_closers) as source:
                async for chunk in source:
                    self.call.check()
                    size += len(chunk)
                    if size > self.call.limits.max_file_bytes:
                        raise FileSystemError("limit_exceeded", "max_file_bytes exceeded", limit="max_file_bytes")
                    self.call.charge_read(len(chunk))
                    yield chunk
        except FileSystemError as exc:
            raise self._error(exc, path) from None

    async def read_small_files(self, paths):
        """Authorize a bounded prefix before storage sees it, then charge actual bytes."""
        call = self.call
        count = min(SMALL_FILE_COUNT, call.limits.max_visited_files - call.counts["max_visited_files"])
        remaining = call.limits.max_total_read_bytes - call.counts["max_total_read_bytes"]
        if count < 1 or remaining < 1:
            return []
        relative = []
        for path in paths[:count]:
            try:
                relative.append(self.resolve(path)[1])
            except FileSystemError:
                if not relative:
                    raise
                break
        limit = min(SMALL_FILE_BYTES, call.limits.max_file_bytes)
        remaining = min(SMALL_FILE_BYTES, remaining)
        try:
            results = await self.reader.read_small_files(relative, file_limit=limit, byte_limit=remaining)
        except FileSystemError as exc:
            raise self._error(exc, paths[0]) from None
        if len(results) > len(relative):
            raise FileSystemError("storage_protocol", "too many small file results")
        for index, data in enumerate(results):
            call.consume("max_visited_files")
            if isinstance(data, FileSystemError):
                results[index] = self._error(data, paths[index])
            else:
                if not isinstance(data, bytes) or len(data) > min(limit, remaining):
                    raise FileSystemError("storage_protocol", "invalid small file result")
                remaining -= len(data)
                call.charge_read(len(data))
        return results

    async def collect(self, path):
        data = bytearray()
        async for chunk in self.read_bytes(path):
            data.extend(chunk)
        return bytes(data)

    async def read_image(self, path, digest):
        data = await self.collect(path)
        if digest is not None and sha256(data).hexdigest() != digest:
            raise FileSystemError("source_expired", "The referenced image changed or expired")
        return data

    async def read_blob(self, raw, *, if_changed_since=None):
        before = await self.stat(raw)
        if if_changed_since is not None and before.change_token == if_changed_since:
            return None
        data = await self.collect(raw)
        if not before.same_observation(await self.stat(raw)) or (before.size is not None and before.size != len(data)):
            raise FileSystemError("file_conflict", f"file changed while reading: {raw}")
        return FileBlob(before, data)

    async def token_for(self, info):
        """Read a file only when the backend cannot establish a condition from stat."""
        if info.change_token is not None:
            return info.change_token
        return (await self.read_blob(info.path)).change_token

    async def mutate(self, path, method, *args, subtree=False, **kwargs):
        path = RemePath.parse(path)
        paths = (path, args[0]) if method == "rename" else (path,)
        async with self.fs.mutation_guard(*paths):
            self.call.check_write()
            return await self.call.mutate(
                self._mutation(path, method, *args, **kwargs), MUTATION_KINDS[method], subtree=subtree
            )

    async def _mutation(self, raw, method, *args, **kwargs):
        path, relative = self.resolve(raw, write=True)
        caps = self.fs.storage.capabilities
        if method not in caps.supported:
            raise FileSystemError("unsupported_operation", f"storage does not support {method}")
        token = kwargs.get("expected_token")
        condition = kwargs.get("condition")
        if condition is not None and condition.kind == "missing" and not self.fs.storage.capabilities.exclusive_create:
            raise FileSystemError("unsupported_operation", f"exclusive create is unavailable: {path}")
        if token is not None or condition is not None and condition.kind == "match":
            if caps.condition_check == "none":
                raise FileSystemError("unsupported_operation", f"conditional writes are unavailable: {path}")
        try:
            receipt = await getattr(self.fs.storage, method)(relative, *args, **kwargs)
        except FileSystemError as exc:
            if method == "rename" and exc.code == "already_exists":
                path = self._bind(args[0])
            raise self._error(exc, path) from None
        return MutationReceipt(
            tuple(self._bind(item) for item in receipt.changed_paths), receipt.change_token, receipt.atomic
        )

    async def write_bytes(self, raw, source, *, condition=WriteCondition()):
        path = self.resolve(raw, write=True)[0]
        if isinstance(source, bytes):
            self.call.consume("max_total_write_bytes", len(source))
            if len(source) > self.call.limits.max_file_bytes:
                raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
        else:
            source = self._bounded_write(source)
        return await self.mutate(path, "write_bytes", source, condition=condition)

    async def _bounded_write(self, source):
        size = 0
        async with _StorageStream(source, self.call.stream_closers):
            async for chunk in source:
                size += len(chunk)
                if size > self.call.limits.max_file_bytes:
                    raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
                self.call.consume("max_total_write_bytes", len(chunk))
                yield chunk

    async def mkdir(self, raw, *, parents=False):
        path = self.resolve(raw, write=True)[0]
        self.protect_root(path)
        targets = [RemePath(path.parts[:i]) for i in range(1, len(path.parts) + 1)] if parents else [path]
        changed = []
        for target in targets:
            if parents:
                try:
                    info = await self.stat(target, navigation=True)
                except FileSystemError as exc:
                    if exc.code != "not_found":
                        raise
                else:
                    if info.kind != "directory":
                        raise FileSystemError("not_directory", f"not a directory: {target}")
                    continue
            try:
                receipt = await self.mutate(target, "mkdir")
            except FileSystemError as exc:
                if not parents or exc.code != "already_exists" or (await self.stat(target)).kind != "directory":
                    raise
            else:
                changed.extend(receipt.changed_paths)
        return MutationReceipt(tuple(changed), atomic=len(changed) == 1)

    async def unlink(self, raw, *, expected_token=None):
        path = self.resolve(raw, write=True)[0]
        self.protect_root(path)
        return await self.mutate(path, "unlink", expected_token=expected_token)

    async def rmdir(self, raw):
        path = self.resolve(raw, write=True)[0]
        self.protect_root(path)
        return await self.mutate(path, "rmdir")

    @staticmethod
    def protect_root(path):
        if path.is_root:
            raise FileSystemError("permission_denied", "cannot mutate a file-system root")

    async def rename(self, raw_source, raw_target, *, overwrite=False):
        source, _ = self.resolve(raw_source, write=True)
        target, target_relative = self.resolve(raw_target, write=True)
        if not self.fs.storage.capabilities.atomic_rename:
            raise FileSystemError("unsupported_operation", "backend cannot rename atomically")
        self.protect_root(source)
        self.protect_root(target)
        if target.is_within(source):
            raise FileSystemError("invalid_path", "invalid move target")
        directory = False
        async for info in self.walk(source, hidden=True):
            if info.kind == "directory" and info.path == source:
                directory = True
                for root in (source, target):
                    if not any(grant.recursive and grant.covers(root) for grant in self.scope.write_paths):
                        raise FileSystemError("permission_denied", f"directory move requires subtree access: {root}")
            self.resolve(info.path, write=True)
            self.resolve(target.join(info.path.relative_to(source)), write=True)
        return await self.mutate(source, "rename", target_relative, overwrite=overwrite, subtree=directory)

    async def set_times(self, raw, **kwargs):
        return await self.mutate(raw, "set_times", **kwargs)
