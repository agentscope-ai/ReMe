"""The only file view available to request operations and commands."""

import fnmatch
from contextlib import aclosing
from dataclasses import replace

from ....schema.file_system import FileSystemError, WriteCondition


class ScopedFileOps:
    def __init__(self, call):
        self.call, self.fs, self.scope = call, call.fs, call.scope

    async def stat(self, path, *, navigation=False):
        self.call.check()
        info = await self.fs._stat(self.scope.require(path, navigation=navigation))
        return self._visible(info)

    def _visible(self, info):
        if not self.scope.allows(info.path):
            return replace(info, size=None, mtime=None, version=None, atime=None, allocated_bytes=None, file_id=None)
        return info

    async def exists(self, path):
        try:
            return await self.stat(path)
        except FileSystemError as exc:
            if exc.code == "not_found":
                return None
            raise

    async def iterdir(self, path, *, hidden=True):
        path = self.scope.require(path, navigation=True)
        async with aclosing(self.fs._iterdir(path)) as entries:
            async for info in entries:
                self.call.check()
                self.call.consume("max_entries")
                if not hidden and info.path.rsplit("/", 1)[-1].startswith("."):
                    continue
                if self.scope.allows(info.path, navigation=True):
                    if info.kind not in ("file", "directory"):
                        raise FileSystemError(
                            "invalid_path", f"symlinks and special files are not allowed: {info.path}"
                        )
                    if (
                        self.scope.allows(info.path)
                        and self.fs.capabilities.allocated_size
                        and info.allocated_bytes is None
                    ):
                        info = await self.fs._stat(info.path)
                    yield self._visible(info)

    async def walk(self, path=".", *, hidden=False, maxdepth=None, depth=0):
        if depth > self.call.limits.max_depth:
            raise FileSystemError("limit_exceeded", "max_depth exceeded")
        info = await self.stat(path, navigation=True)
        if self.scope.allows(info.path):
            yield info
        if info.kind == "directory" and (maxdepth is None or depth < maxdepth):
            async for child in self.iterdir(path, hidden=hidden):
                async for entry in self.walk(child.path, hidden=hidden, maxdepth=maxdepth, depth=depth + 1):
                    yield entry

    async def glob(self, pattern):
        # Enumerate from the static prefix, never the physical workspace.
        prefix = []
        for part in pattern.split("/"):
            if any(char in part for char in "*?["):
                break
            prefix.append(part)
        root = "/".join(prefix) or "."
        if root == pattern:
            return [pattern]
        matches = []
        async for info in self.walk(root):
            if fnmatch.fnmatchcase(info.path, pattern) and info.path.count("/") == pattern.count("/"):
                matches.append(info.path)
        return sorted(matches)

    async def read_bytes(self, path):
        path = self.scope.require(path)
        self.call.consume("max_visited_files")
        size = 0
        async with aclosing(self.fs._read_bytes(path)) as source:
            async for chunk in source:
                self.call.check()
                size += len(chunk)
                if size > self.call.limits.max_file_bytes:
                    raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
                self.call.consume("max_total_read_bytes", len(chunk))
                yield chunk

    async def collect(self, path):
        data = bytearray()
        async for chunk in self.read_bytes(path):
            data.extend(chunk)
        return bytes(data)

    async def write_bytes(self, path, source, *, condition=WriteCondition()):
        path = self.scope.require(path, write=True)
        if isinstance(source, bytes):
            self.call.consume("max_total_write_bytes", len(source))
            if len(source) > self.call.limits.max_file_bytes:
                raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
        else:
            source = self._bounded_write(source)
        return await self.call.mutate(self.fs._write_bytes(path, source, condition=condition))

    async def _bounded_write(self, source):
        size = 0
        async with aclosing(source):
            async for chunk in source:
                size += len(chunk)
                if size > self.call.limits.max_file_bytes:
                    raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
                self.call.consume("max_total_write_bytes", len(chunk))
                yield chunk

    async def mkdir(self, path, *, parents=False):
        from ....schema.file_system import MutationReceipt

        path = self.scope.require(path, write=True)
        if not parents:
            return await self.call.mutate(self.fs._mkdir(path, parents=False))
        changed = []
        parts = path.split("/")
        for index in range(1, len(parts) + 1):
            parent = "/".join(parts[:index])
            try:
                info = await self.stat(parent, navigation=True)
            except FileSystemError as exc:
                if exc.code != "not_found":
                    raise
            else:
                if info.kind != "directory":
                    raise FileSystemError("not_directory", f"not a directory: {parent}")
                continue
            self.scope.require(parent, write=True)
            try:
                receipt = await self.call.mutate(self.fs._mkdir(parent, parents=False))
                changed.extend(receipt.changed_paths)
            except FileSystemError as exc:
                if exc.code != "already_exists" or (await self.stat(parent)).kind != "directory":
                    raise
        return MutationReceipt(tuple(changed), atomic=len(changed) == 1)

    async def unlink(self, path, *, version=None):
        path = self.scope.require(path, write=True)
        if path == ".":
            raise FileSystemError("permission_denied", "cannot delete the workspace root")
        return await self.call.mutate(self.fs._unlink(path, expected_version=version))

    async def rmdir(self, path):
        path = self.scope.require(path, write=True)
        if path == ".":
            raise FileSystemError("permission_denied", "cannot delete the workspace root")
        return await self.call.mutate(self.fs._rmdir(path))

    async def rename(self, source, target, *, overwrite=False):
        source, target = (self.scope.require(p, write=True) for p in (source, target))
        if source == "." or target == "." or target.startswith(source + "/"):
            raise FileSystemError("invalid_path", "invalid move target")
        # Recursive mutations authorize every existing source and target entry.
        async for info in self.walk(source, hidden=True):
            self.scope.require(info.path, write=True)
            suffix = info.path[len(source) :]
            self.scope.require(target + suffix, write=True)
        return await self.call.mutate(self.fs._rename(source, target, overwrite=overwrite, require_atomic=True))

    async def set_times(self, path, **kwargs):
        path = self.scope.require(path, write=True)
        return await self.call.mutate(self.fs._set_times(path, **kwargs))
