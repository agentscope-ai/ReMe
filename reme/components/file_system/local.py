"""Local primitives: no-follow traversal, conditional publication, and bounded I/O."""

import asyncio
import ctypes
import errno
import itertools
import os
import stat
import sys
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone

from ...core.registry import R
from ...schema.file_system import FileInfo, FileSystemCapabilities, FileSystemError, MutationReceipt
from ...utils.async_utils import finish_cleanup
from .base import BaseFileSystem
from ._core.context import logical_path


def _version(info):
    return f"{info.st_dev:x}:{info.st_ino:x}:{info.st_size:x}:{info.st_mtime_ns:x}:{info.st_ctime_ns:x}"


def _error(exc, path):
    code = {
        errno.ENOENT: "not_found",
        errno.EEXIST: "already_exists",
        errno.ENOTDIR: "not_directory",
        errno.EISDIR: "is_directory",
        errno.ENOTEMPTY: "not_empty",
        errno.ELOOP: "invalid_path",
        errno.EACCES: "permission_denied",
        errno.EPERM: "permission_denied",
        errno.EXDEV: "unsupported_operation",
    }.get(exc.errno, "io_error")
    return FileSystemError(code, f"{code}: {path}")


@R.register("local")
class LocalFileSystem(BaseFileSystem):
    @property
    def capabilities(self):
        return FileSystemCapabilities(
            True, True, True, "optimistic", True, True, os.name == "nt" or hasattr(os.stat_result, "st_blocks")
        )

    async def _open_backend(self):
        self._root_fd = None
        self._locks = {}
        self._io_slots = asyncio.Semaphore(self.max_concurrent_operations)
        self._os = os
        if os.name == "nt":
            from ._core.windows_io import WindowsIO

            self._os = WindowsIO()
        await self._io(lambda: self.workspace_path.mkdir(parents=True, exist_ok=True))
        self._root_fd = self._os.open(self.workspace_path, os.O_RDONLY | self._os.O_DIRECTORY | self._os.O_NOFOLLOW)

    async def _close_backend(self):
        if getattr(self, "_root_fd", None) is not None:
            self._os.close(self._root_fd)
            self._root_fd = None

    async def _io(self, function, *args):
        async with self._io_slots:
            task = asyncio.create_task(asyncio.to_thread(function, *args))
            try:
                return await finish_cleanup(task)
            except asyncio.CancelledError:
                if task.done() and not task.cancelled() and task.exception() is None:
                    receipt = task.result()
                    if isinstance(receipt, MutationReceipt):
                        raise FileSystemError(
                            "cancelled",
                            "mutation completed during cancellation",
                            changed_paths=list(receipt.changed_paths),
                        ) from None
                raise

    @asynccontextmanager
    async def _locked(self, *paths):
        acquired = []
        try:
            for path in sorted(set(paths)):
                entry = self._locks.setdefault(path, [asyncio.Lock(), 0])
                entry[1] += 1
                try:
                    await entry[0].acquire()
                except BaseException:
                    entry[1] -= 1
                    if not entry[1]:
                        self._locks.pop(path, None)
                    raise
                acquired.append((path, entry))
            yield
        finally:
            for path, entry in reversed(acquired):
                entry[0].release()
                entry[1] -= 1
                if not entry[1]:
                    self._locks.pop(path, None)

    @contextmanager
    def _parent(self, raw):
        path = logical_path(raw)
        descriptor = self._os.dup(self._root_fd)
        parts = path.split("/")
        try:
            for part in parts[:-1]:
                child = self._os.open(part, os.O_RDONLY | self._os.O_DIRECTORY | self._os.O_NOFOLLOW, dir_fd=descriptor)
                self._os.close(descriptor)
                descriptor = child
            yield descriptor, parts[-1]
        except OSError as exc:
            raise _error(exc, path) from exc
        finally:
            self._os.close(descriptor)

    def _info(self, path, info, *, listing=False):
        kind = "directory" if stat.S_ISDIR(info.st_mode) else "file" if stat.S_ISREG(info.st_mode) else "special"
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            kind = "symlink"
        if kind not in ("file", "directory") and not listing:
            raise FileSystemError("invalid_path", f"symlinks and special files are not allowed: {path}")
        return FileInfo(
            path,
            kind,
            info.st_size,
            datetime.fromtimestamp(info.st_mtime, timezone.utc),
            _version(info),
            datetime.fromtimestamp(info.st_atime, timezone.utc),
            info.st_blocks * 512 if hasattr(info, "st_blocks") else getattr(info, "allocated_bytes", None),
            f"{info.st_dev:x}:{info.st_ino:x}",
        )

    def _stat_sync(self, path):
        with self._parent(path) as (parent, name):
            return self._info(path, self._os.stat(name, dir_fd=parent, follow_symlinks=False))

    async def _stat(self, path):
        return await self._io(self._stat_sync, logical_path(path))

    async def _iterdir(self, path):
        with self._parent(path) as (parent, name):
            descriptor = self._os.open(name, os.O_RDONLY | self._os.O_DIRECTORY | self._os.O_NOFOLLOW, dir_fd=parent)
            try:
                with self._os.scandir(descriptor) as entries:

                    def batch_entries():
                        result = []
                        for entry in itertools.islice(entries, 128):
                            child = entry.name if path == "." else f"{path}/{entry.name}"
                            result.append(self._info(child, entry.stat(follow_symlinks=False), listing=True))
                        return result

                    while batch := await self._io(batch_entries):
                        for info in batch:
                            yield info
            finally:
                self._os.close(descriptor)

    async def _read_bytes(self, path):
        with self._parent(path) as (parent, name):
            descriptor = self._os.open(name, os.O_RDONLY | self._os.O_NOFOLLOW | self._os.O_NONBLOCK, dir_fd=parent)
            try:
                before = self._info(path, self._os.fstat(descriptor))
                if before.kind != "file":
                    raise FileSystemError("is_directory", f"not a regular file: {path}")
                while chunk := await self._io(os.read, descriptor, 65536):
                    yield chunk
                if (
                    _version(self._os.fstat(descriptor)) != before.version
                    or (await self._stat(path)).version != before.version
                ):
                    raise FileSystemError("file_conflict", f"file changed while reading: {path}")
            finally:
                self._os.close(descriptor)

    def _condition(self, path, condition):
        try:
            info = self._stat_sync(path)
        except FileSystemError as exc:
            if exc.code != "not_found":
                raise
            info = None
        if info is not None and info.kind != "file":
            raise FileSystemError("is_directory", f"not a regular file: {path}")
        if condition.kind == "missing" and info is not None:
            raise FileSystemError("already_exists", f"file already exists: {path}")
        if condition.kind == "version" and (info is None or info.version != condition.version):
            raise FileSystemError("file_conflict", f"file version changed: {path}")

    async def _write_bytes(self, path, data, *, condition):
        async with self._locked(path):
            with self._parent(path) as (parent, name):
                temporary = ".reme-" + uuid.uuid4().hex
                descriptor = self._os.open(
                    temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | self._os.O_NOFOLLOW, 0o600, dir_fd=parent
                )
                try:
                    self._condition(path, condition)
                    if isinstance(data, bytes):
                        await self._io(self._write_all, descriptor, data)
                    else:
                        async for chunk in data:
                            await self._io(self._write_all, descriptor, chunk)
                    await self._io(os.fsync, descriptor)

                    def publish():
                        self._condition(path, condition)
                        if condition.kind == "missing":
                            self._os.link(temporary, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                            self._os.unlink(temporary, dir_fd=parent)
                        else:
                            self._os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
                        return MutationReceipt((path,), self._stat_sync(path).version, True)

                    return await self._io(publish)
                finally:
                    self._os.close(descriptor)
                    try:
                        self._os.unlink(temporary, dir_fd=parent)
                    except FileNotFoundError:
                        pass

    @staticmethod
    def _write_all(descriptor, data):
        view = memoryview(data)
        while view:
            count = os.write(descriptor, view)
            if count == 0:
                raise OSError("write made no progress")
            view = view[count:]

    async def _mkdir(self, path, *, parents=False):
        changed = []

        def create():
            parts = path.split("/")
            targets = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)] if parents else [path]
            try:
                for target in targets:
                    with self._parent(target) as (parent, name):
                        try:
                            self._os.mkdir(name, dir_fd=parent)
                            changed.append(target)
                        except FileExistsError:
                            if not parents or self._stat_sync(target).kind != "directory":
                                raise
                return MutationReceipt(tuple(changed), atomic=len(changed) == 1)
            except FileSystemError as exc:
                exc.details["changed_paths"] = changed
                raise

        async with self._locked(path):
            return await self._io(create)

    async def _rename(self, src, dst, *, overwrite=False, require_atomic=True):
        def rename():
            self._stat_sync(src)
            try:
                target = self._stat_sync(dst)
            except FileSystemError as exc:
                if exc.code != "not_found":
                    raise
                target = None
            if target is not None and (not overwrite or target.kind == "directory"):
                raise FileSystemError("already_exists", f"target already exists: {dst}")
            with self._parent(src) as (left, name), self._parent(dst) as (right, target_name):
                if overwrite:
                    self._os.replace(name, target_name, src_dir_fd=left, dst_dir_fd=right)
                elif os.name == "nt":
                    self._os.rename(name, target_name, src_dir_fd=left, dst_dir_fd=right)
                else:
                    libc = ctypes.CDLL(None, use_errno=True)
                    if sys.platform == "darwin":
                        function, flags = libc.renameatx_np, 4
                    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
                        function, flags = libc.renameat2, 1
                    else:
                        raise FileSystemError("unsupported_operation", "atomic no-replace rename is unavailable")
                    if function(left, os.fsencode(name), right, os.fsencode(target_name), flags) != 0:
                        raise _error(OSError(ctypes.get_errno(), "rename failed"), src)
                return MutationReceipt((src, dst), self._stat_sync(dst).version, True)

        async with self._locked(src, dst):
            return await self._io(rename)

    async def _unlink(self, path, *, expected_version=None):
        def unlink():
            info = self._stat_sync(path)
            if expected_version is not None and expected_version != info.version:
                raise FileSystemError("file_conflict", f"file version changed: {path}")
            with self._parent(path) as (parent, name):
                self._os.unlink(name, dir_fd=parent)
            return MutationReceipt((path,), atomic=True)

        async with self._locked(path):
            return await self._io(unlink)

    async def _rmdir(self, path):
        def remove():
            with self._parent(path) as (parent, name):
                self._os.rmdir(name, dir_fd=parent)
            return MutationReceipt((path,), atomic=True)

        async with self._locked(path):
            return await self._io(remove)

    async def _set_times(self, path, *, atime_ns=None, mtime_ns=None, expected_version=None):
        def update():
            with self._parent(path) as (parent, name):
                before = self._os.stat(name, dir_fd=parent, follow_symlinks=False)
                self._info(path, before)
                if expected_version is not None and expected_version != _version(before):
                    raise FileSystemError("file_conflict", f"file version changed: {path}")
                self._os.utime(
                    name,
                    ns=(
                        before.st_atime_ns if atime_ns is None else atime_ns,
                        before.st_mtime_ns if mtime_ns is None else mtime_ns,
                    ),
                    dir_fd=parent,
                    follow_symlinks=False,
                )
                return MutationReceipt((path,), self._stat_sync(path).version, True)

        async with self._locked(path):
            return await self._io(update)
