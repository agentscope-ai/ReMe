"""Local filesystem with pinned directories and platform-specific no-follow I/O."""

import asyncio
import ctypes
import errno
import itertools
import os
import stat
import sys
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from weakref import WeakValueDictionary

from reme.app import TaskContext, register
from reme.core.schema.file_path import (
    BackendPath,
    PathGrant,
    RemePath,
    validate_portable_filename,
)
from reme.core.schema.file_system_error import FileSystemError, UnsupportedFileType
from reme.core.workspace import lock_workspace, runtime_directories
from reme.plugins.file_system.schema.storage import (
    BackendMutationReceipt,
    FileStat,
    StorageOperations,
    UnsupportedEntry,
    content_size,
    content_token,
    listed_child,
)
from reme.plugins.file_system.schema.storage_config import LocalStorageConfig

from .base import BaseStorage, WriteContent


def _token(info):
    return f"{info.st_dev:x}:{info.st_ino:x}:{info.st_size:x}:{info.st_mtime_ns:x}:{info.st_ctime_ns:x}"


def _error(exc, path):
    # Each component is opened separately with O_NOFOLLOW. The final
    # open can still encounter a link after a successful stat.
    if exc.errno == errno.ELOOP:
        return UnsupportedFileType("invalid_path", f"invalid_path: {path}")
    code = {
        errno.ENOENT: "not_found",
        errno.EEXIST: "already_exists",
        errno.ENOTDIR: "not_directory",
        errno.EISDIR: "is_directory",
        errno.ENOTEMPTY: "not_empty",
        errno.EACCES: "permission_denied",
        errno.EPERM: "permission_denied",
        errno.EXDEV: "unsupported_operation",
    }.get(exc.errno, "io_error")
    return FileSystemError(code, f"{code}: {path}")


@contextmanager
def _committed(*paths):
    """After the filesystem change, even a failed metadata read must report it."""
    try:
        yield
    except FileSystemError as exc:
        exc.details["changed_paths"] = list(paths)
        raise
    except OSError as exc:
        error = _error(exc, paths[-1])
        error.details["changed_paths"] = list(paths)
        raise error from exc


class _LocalWorkspace:
    """All Local mounts of one host share publication and recovery locks."""

    def __init__(self):
        self.publish = asyncio.Lock()
        self.resources = asyncio.Lock()
        self.updates = WeakValueDictionary()
        self.staging = set()
        self.owner = ExitStack()
        self.mounts = 0

    @contextmanager
    def claim(self, root):
        # Independent tasks have no running ReMe application to hold the lock.
        if not self.mounts:
            self.owner.enter_context(lock_workspace(root))
        self.mounts += 1
        try:
            yield
        finally:
            self.mounts -= 1
            if not self.mounts:
                self.owner.close()


@register("local")
class LocalStorage(BaseStorage):
    settings_model = LocalStorageConfig
    record_read_passes = (1, 1)

    def __init__(self, *, backend="local", **kwargs):
        super().__init__(backend=backend, **kwargs)
        self.root = BackendPath(() if self.config.path == "." else tuple(self.config.path.split("/")))
        self._root_fd = None
        self._workspace = ExitStack()
        self._publish_lock = asyncio.Lock()

    def _private_roots(self):
        yield from super()._private_roots()
        if self.app is not None:
            yield from runtime_directories(self.paths)

    def _private(self, parts, *, ancestors=False):
        if parts and parts[-1].casefold() in self._staging:
            return True
        return self._reserved_path(self.root.parts + parts, ancestors=ancestors)

    def _check_name(self, parent, name):
        if os.name == "nt":
            try:
                validate_portable_filename(name)
            except ValueError as exc:
                raise FileSystemError("unsupported_filename", str(exc)) from exc
        elif sys.platform != "darwin":
            return
        try:
            self._os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return
        with self._os.scandir(parent) as entries:
            if any(entry.name == name for entry in entries):
                return
        raise FileSystemError("path_alias_not_allowed", "use the stored spelling of the filename")

    guarantees = StorageOperations(
        exclusive_create=True,
        atomic_replace=True,
        atomic_rename=True,
        condition_check="optimistic",
        allocated_size=os.name == "nt" or hasattr(os.stat_result, "st_blocks"),
    )

    async def _start(self):
        self._root_fd = None
        if self.app is not None:
            state = self.app.metadata.setdefault("local.workspace", _LocalWorkspace())
            if isinstance(self.app, TaskContext):
                self._workspace.enter_context(state.claim(self.paths.workspace))
            self._publish_lock = state.publish
            self._staging = state.staging
            self.resource_lock = state.resources
            self.update_locks = state.updates
        self._locks = WeakValueDictionary()
        self._os = os
        if os.name == "nt":
            self._os = WindowsIO()
        if self._private(()):
            raise FileSystemError("permission_denied", "reserved workspace path")
        await self._io(lambda: self.paths.workspace.mkdir(parents=True, exist_ok=True))
        descriptor = self._os.open(self.paths.workspace, os.O_RDONLY | self._os.O_DIRECTORY | self._os.O_NOFOLLOW)
        try:
            for part in self.root.parts:
                self._check_name(descriptor, part)
                try:
                    self._os.mkdir(part, dir_fd=descriptor)
                except FileExistsError:
                    pass
                child = self._os.open(part, os.O_RDONLY | self._os.O_DIRECTORY | self._os.O_NOFOLLOW, dir_fd=descriptor)
                self._os.close(descriptor)
                descriptor = child
            self._root_fd = descriptor
        except BaseException:
            self._os.close(descriptor)
            raise

    async def _close(self):
        with self._workspace:
            if self._root_fd is not None:
                self._os.close(self._root_fd)
                self._root_fd = None

    @asynccontextmanager
    async def _locked(self, *paths):
        async with AsyncExitStack() as stack:
            for path in sorted(set(paths)):
                await stack.enter_async_context(self._locks.setdefault(path, asyncio.Lock()))
            yield

    @contextmanager
    def _parent(self, raw):
        if not isinstance(raw, BackendPath):
            raise TypeError("backend operations require BackendPath")
        path = raw
        if self._private(path.parts):
            raise FileSystemError("permission_denied", "reserved workspace path")
        # Each concurrent spelling check needs its own directory cursor.
        descriptor = self._root_fd
        if descriptor is None:
            raise FileSystemError("closed", "storage is closed")
        if sys.platform == "darwin" or os.name == "nt":
            descriptor = self._os.open(".", os.O_RDONLY | self._os.O_DIRECTORY, dir_fd=self._root_fd)
        parts = path.parts or (".",)
        try:
            for part in parts[:-1]:
                self._check_name(descriptor, part)
                child = self._os.open(part, os.O_RDONLY | self._os.O_DIRECTORY | self._os.O_NOFOLLOW, dir_fd=descriptor)
                if descriptor != self._root_fd:
                    self._os.close(descriptor)
                descriptor = child
            if not path.is_root:
                self._check_name(descriptor, parts[-1])
            yield descriptor, parts[-1]
        except OSError as exc:
            raise _error(exc, path) from exc
        finally:
            if descriptor != self._root_fd:
                self._os.close(descriptor)

    def _info(self, path, info, *, listing=False):
        kind = "directory" if stat.S_ISDIR(info.st_mode) else "file" if stat.S_ISREG(info.st_mode) else "special"
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            kind = "symlink"
        if kind not in ("file", "directory") and not listing:
            raise UnsupportedFileType("invalid_path", f"symlinks and special files are not allowed: {path}")
        # Reparse points are listed without opening a handle to query ChangeTime.
        changed = None if os.name == "nt" and kind == "symlink" else info.st_ctime_ns
        return FileStat(
            path,
            kind,
            info.st_size,
            info.st_mtime_ns,
            _token(info) if changed and changed % 10**9 else None,
            info.st_atime_ns,
            (info.st_blocks * 512 if hasattr(info, "st_blocks") else getattr(info, "allocated_bytes", None)),
            f"{info.st_dev:x}:{info.st_ino:x}",
            ctime_ns=changed,
            btime_ns=getattr(
                info, "st_birthtime_ns", int(info.st_birthtime * 10**9) if hasattr(info, "st_birthtime") else None
            ),
            inode=info.st_ino,
            nlink=info.st_nlink,
            mode=info.st_mode if os.name != "nt" else None,
            uid=info.st_uid,
            gid=info.st_gid,
        )

    def _stat_sync(self, path):
        with self._parent(path) as (parent, name):
            return self._info(path, self._os.stat(name, dir_fd=parent, follow_symlinks=False))

    async def stat(self, path):
        return await self._io(self._stat_sync, path)

    async def iterdir(self, path):
        stack = ExitStack()

        def open_directory():
            parent, name = stack.enter_context(self._parent(path))
            descriptor = self._os.open(name, os.O_RDONLY | self._os.O_DIRECTORY | self._os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(self._os.close, descriptor)
            entries = stack.enter_context(self._os.scandir(descriptor))
            return (entry for entry in entries if not self._private(path.parts + (entry.name,)))

        def page(entries):
            batch = []
            for entry in itertools.islice(entries, 128):
                child = listed_child(path, entry.name)
                if isinstance(child, UnsupportedEntry):
                    batch.append(child)
                    continue
                info = entry.stat(follow_symlinks=False)
                if os.name == "nt" and not info.st_file_attributes & 0x400:
                    # Windows directory entries omit the device and file ID used in file identity.
                    info = self._os.stat(entry.path, follow_symlinks=False)
                batch.append(self._info(child, info, listing=True))
            return batch

        try:
            entries = await self._io(open_directory)
            while batch := await self._io(page, entries):
                for info in batch:
                    yield info
        except OSError as exc:
            raise _error(exc, path) from exc
        finally:
            await self._io(stack.close)

    @contextmanager
    def _open_file(self, path, *, access=os.O_RDONLY):
        with self._parent(path) as (parent, name):
            descriptor = self._os.open(name, access | self._os.O_NOFOLLOW | self._os.O_NONBLOCK, dir_fd=parent)
            try:
                before = self._os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode) or getattr(before, "st_file_attributes", 0) & 0x400:
                    self._info(path, before)
                    raise FileSystemError("is_directory", f"not a regular file: {path}")
                yield descriptor, before
            finally:
                self._os.close(descriptor)

    def _verify_read(self, path, descriptor, before):
        with self._parent(path) as (parent, name):
            current = self._os.stat(name, dir_fd=parent, follow_symlinks=False)
            change_token = _token(before)
            if _token(self._os.fstat(descriptor)) != change_token or _token(current) != change_token:
                raise FileSystemError("file_conflict", f"file changed while reading: {path}")

    def _read_small(self, path, limit):
        with self._open_file(path) as (descriptor, before):
            if before.st_size > limit:
                return None
            data = os.read(descriptor, before.st_size)
            self._verify_read(path, descriptor, before)
            if len(data) != before.st_size:
                raise FileSystemError("file_conflict", f"file changed while reading: {path}")
            return data

    async def read_bytes(self, path):
        with self._open_file(path) as (descriptor, before):
            size = 65536
            while chunk := await self._io(os.read, descriptor, size):
                yield chunk
                size = 262144
            await self._io(self._verify_read, path, descriptor, before)

    def _reserve_verification(self, token):
        # Reserve on the event loop before the worker reads the exact size in this condition.
        charge = self._verification_budget.get()
        size = content_size(token)
        if charge and size is not None:
            charge(size)

    def _guard_token(self, info, expected):
        # Whole-second status times cannot rule out a rewrite.
        if info.change_token is not None or info.kind != "file":
            return info.change_token
        if content_size(expected) != info.size:
            return None
        digest = sha256()
        with self._open_file(info.path) as (fd, before):
            remaining = info.size
            while remaining:
                chunk = os.read(fd, min(remaining, 262144))
                if not chunk:
                    raise FileSystemError("file_conflict", f"file changed: {info.path}")
                digest.update(chunk)
                remaining -= len(chunk)
            self._verify_read(info.path, fd, before)
            if before.st_size != info.size:
                raise FileSystemError("file_conflict", f"file changed: {info.path}")
        return content_token(info.size, digest.hexdigest())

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
        if condition.kind == "match" and (
            info is None or self._guard_token(info, condition.change_token) != condition.change_token
        ):
            raise FileSystemError("file_conflict", f"file changed: {path}")
        if condition.require_writable and info is not None:
            self._check_distinct_files(condition.source_file_id, info.file_id)
            # A directory may permit replacement even when the file cannot be opened for writing.
            with self._open_file(path, access=os.O_WRONLY):
                pass
        return info

    def _check_parent(self, path, original):
        """The staged file travels with a renamed directory, even if its old name is reused."""
        try:
            with self._parent(path) as (current, _):
                if os.path.samestat(original, self._os.stat(".", dir_fd=current, follow_symlinks=False)):
                    return
        except FileSystemError as exc:
            if exc.code not in {"not_found", "not_directory"}:
                raise
        raise FileSystemError("file_conflict", f"parent directory changed while writing: {path}")

    async def write_bytes(self, path, data, *, condition):
        async with self._locked(path):
            with self._parent(path) as (parent, name), self._staging_name() as temporary:
                original = self._os.stat(".", dir_fd=parent, follow_symlinks=False)
                descriptor = self._os.open(
                    temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | self._os.O_NOFOLLOW, 0o600, dir_fd=parent
                )
                try:
                    # Check streams before consuming them. For buffered bytes, one digest
                    # check under the publish lock is enough, even on coarse filesystems.
                    if not isinstance(data, bytes) or content_size(condition.change_token) is None:
                        self._reserve_verification(condition.change_token)
                        await self._io(self._condition, path, condition)
                    content = WriteContent(data)
                    async for chunk in content:
                        await self._io(self._write_all, descriptor, chunk)
                    await self._io(os.fsync, descriptor)
                    if os.name == "nt":
                        # Windows finalizes the last-write timestamp when the writer closes.
                        self._os.close(descriptor)
                        descriptor = None

                    def publish():
                        self._check_parent(path, original)
                        previous = self._condition(path, condition)
                        mode = None
                        if previous is not None and previous.needs_mode_restore:
                            staged = os.fstat(descriptor)
                            mode = previous.replacement_mode(staged.st_uid, staged.st_gid)
                        if condition.kind == "missing":
                            self._os.link(temporary, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                        else:
                            self._os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
                        with _committed(path):
                            if condition.kind == "missing":
                                self._os.unlink(temporary, dir_fd=parent)
                            # Keep the temporary name private. Change the pinned file after publication.
                            if mode is not None:
                                os.fchmod(descriptor, mode)
                            token = self._stat_sync(path).change_token or content.token
                            return BackendMutationReceipt((path,), token, True)

                    # Only the final checks, replacement and receipt need to exclude renames.
                    async with self._publish_lock:
                        self._reserve_verification(condition.change_token)
                        return await self._io(publish)
                finally:
                    if descriptor is not None:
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

    async def _mutate(self, operation, *paths, expected_token=None):
        # A path lock alone cannot exclude a rename of an ancestor directory.
        async with self._locked(*paths), self._publish_lock:
            self._reserve_verification(expected_token)
            return await self._io(operation)

    async def mkdir(self, path):
        def create():
            with self._parent(path) as (parent, name):
                self._os.mkdir(name, dir_fd=parent)
            return BackendMutationReceipt((path,), atomic=True)

        return await self._mutate(create, path)

    async def rename(self, src, dst, *, overwrite=False):
        if any(self._private(path.parts, ancestors=True) for path in (src, dst)):
            raise FileSystemError("permission_denied", "reserved workspace path")

        def rename():
            source = self._stat_sync(src)
            try:
                target = self._stat_sync(dst)
            except FileSystemError as exc:
                if exc.code != "not_found":
                    raise
                target = None
            if target is not None:
                self._check_rename_target(source, target, overwrite=overwrite)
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
                with _committed(src, dst):
                    return BackendMutationReceipt((src, dst), self._stat_sync(dst).change_token, True)

        return await self._mutate(rename, src, dst)

    async def unlink(self, path, *, expected_token=None):
        def unlink():
            with self._parent(path) as (parent, name):
                info = self._info(path, self._os.stat(name, dir_fd=parent, follow_symlinks=False))
                if expected_token is not None and expected_token != self._guard_token(info, expected_token):
                    raise FileSystemError("file_conflict", f"file changed: {path}")
                self._os.unlink(name, dir_fd=parent)
            return BackendMutationReceipt((path,), atomic=True)

        return await self._mutate(unlink, path, expected_token=expected_token)

    async def rmdir(self, path):
        if self._private(path.parts, ancestors=True):
            raise FileSystemError("permission_denied", "reserved workspace path")

        def remove():
            with self._parent(path) as (parent, name):
                self._os.rmdir(name, dir_fd=parent)
            return BackendMutationReceipt((path,), atomic=True)

        return await self._mutate(remove, path)

    async def set_times(self, path, *, atime_ns=None, mtime_ns=None, expected_token=None):
        def update():
            with self._parent(path) as (parent, name):
                before = self._os.stat(name, dir_fd=parent, follow_symlinks=False)
                info = self._info(path, before)
                if expected_token is not None and expected_token != self._guard_token(info, expected_token):
                    raise FileSystemError("file_conflict", f"file changed: {path}")
                self._os.utime(
                    name,
                    ns=(
                        before.st_atime_ns if atime_ns is None else atime_ns,
                        before.st_mtime_ns if mtime_ns is None else mtime_ns,
                    ),
                    dir_fd=parent,
                    follow_symlinks=False,
                )
                with _committed(path):
                    after = self._os.stat(name, dir_fd=parent, follow_symlinks=False)
                    return BackendMutationReceipt((path,), self._info(path, after).change_token, True)

        return await self._mutate(update, path, expected_token=expected_token)

    async def map_workspace_paths(self, allowed):
        if allowed is None:
            return None
        if not isinstance(allowed, (list, tuple)):
            return ()
        root = self.paths.workspace.joinpath(*self.root.parts)
        result = []
        for value in allowed:
            if not isinstance(value, (str, Path)):
                return ()
            raw = str(value)
            if not raw or raw.startswith("~") or "://" in raw:
                return ()
            native = Path(raw)
            native = native if native.is_absolute() else self.paths.workspace / native
            try:
                BackendPath(native.relative_to(self.paths.workspace).parts)
                if root.is_relative_to(native):
                    result.append(PathGrant(RemePath()))
                    continue
                relative = BackendPath(native.relative_to(root).parts)
                info = await self.stat(relative)
            except FileSystemError as exc:
                if exc.code != "not_found":
                    return ()
                recursive = True
            except (ValueError, OSError):
                return ()
            else:
                recursive = info.kind == "directory"
            result.append(PathGrant(RemePath(relative.parts), recursive))
        return tuple(result)


@dataclass
class Directory:
    path: str
    handle: int


class WindowsIO:
    EPOCH_TICKS = 116444736000000000
    FILE_BASIC_INFO = 0
    FILE_STANDARD_INFO = 1
    FILE_RENAME_INFO_EX = 22
    FILE_RENAME_REPLACE_IF_EXISTS = 0x01
    FILE_RENAME_POSIX_SEMANTICS = 0x02
    DELETE = 0x10000
    FILE_READ_ATTRIBUTES = 0x80
    FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
    FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK = 1 << 28, 1 << 29, 1 << 30

    class BasicInfo(ctypes.Structure):
        _fields_ = [
            ("created", ctypes.c_longlong),
            ("accessed", ctypes.c_longlong),
            ("written", ctypes.c_longlong),
            ("changed", ctypes.c_longlong),
            ("attributes", wintypes.DWORD),
        ]

    class StandardInfo(ctypes.Structure):
        _fields_ = [
            ("allocation", ctypes.c_longlong),
            ("size", ctypes.c_longlong),
            ("links", wintypes.DWORD),
            ("deleting", ctypes.c_ubyte),
            ("directory", ctypes.c_ubyte),
        ]

    def __init__(self):
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        self.kernel.CreateFileW.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.GetFileInformationByHandleEx.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        self.kernel.SetFileInformationByHandle.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        self.kernel.SetFileTime.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

    def __getattr__(self, name):
        return getattr(os, name)

    def _path(self, path, parent):
        return os.path.join(parent.path, path) if parent is not None else os.fspath(path)

    def _handle(
        self, path, *, access=0x80, create=3, allow_directory=False, require_directory=False, share_delete=False
    ):
        # BACKUP_SEMANTICS permits directories, but also opens ordinary files.
        flags = self.FILE_FLAG_OPEN_REPARSE_POINT
        if allow_directory or require_directory:
            flags |= self.FILE_FLAG_BACKUP_SEMANTICS
        handle = self.kernel.CreateFileW(path, access, 3 | (4 if share_delete else 0), None, create, flags, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        tag = (wintypes.DWORD * 2)()
        try:
            if not self.kernel.GetFileInformationByHandleEx(handle, 9, ctypes.byref(tag), ctypes.sizeof(tag)):
                raise ctypes.WinError(ctypes.get_last_error())
            if tag[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise UnsupportedFileType("invalid_path", "reparse points are not allowed")
            if require_directory and not tag[0] & stat.FILE_ATTRIBUTE_DIRECTORY:
                raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), path)
            return handle
        except BaseException:
            self.kernel.CloseHandle(handle)
            raise

    @contextmanager
    def _checked(self, path, *, access=0x80, allow_directory=False):
        handle = self._handle(path, access=access, allow_directory=allow_directory)
        try:
            yield handle
        finally:
            self.kernel.CloseHandle(handle)

    def open(self, path, flags, mode=0o600, *, dir_fd=None):
        path = self._path(path, dir_fd)
        if flags & self.O_DIRECTORY:
            return Directory(path, self._handle(path, require_directory=True))
        write = bool(flags & (os.O_WRONLY | os.O_RDWR))
        access = (0x40000000 | self.FILE_READ_ATTRIBUTES) if write else 0x80000000
        create = 1 if flags & os.O_EXCL else 2 if flags & os.O_TRUNC else 4 if flags & os.O_CREAT else 3
        # Readers pin the file contents, not its name. A replacement is detected at EOF.
        handle = self._handle(path, access=access, create=create, share_delete=True)
        return self._descriptor(handle, os.O_WRONLY if write else os.O_RDONLY)

    def _descriptor(self, handle, flags):
        import msvcrt

        try:
            return msvcrt.open_osfhandle(handle, flags | os.O_BINARY)
        except BaseException:
            self.kernel.CloseHandle(handle)
            raise

    def close(self, descriptor):
        if isinstance(descriptor, Directory):
            self.kernel.CloseHandle(descriptor.handle)
        else:
            os.close(descriptor)

    def stat(self, name, *, dir_fd=None, follow_symlinks=False):
        path = self._path(name, dir_fd)
        handle = self._handle(path, allow_directory=True)
        descriptor = self._descriptor(handle, os.O_RDONLY)
        try:
            return self.fstat(descriptor)
        finally:
            os.close(descriptor)

    def fstat(self, descriptor):
        import msvcrt

        result = os.fstat(descriptor)
        handle = msvcrt.get_osfhandle(descriptor)
        basic = self.BasicInfo()
        standard = self.StandardInfo()
        for kind, info in ((self.FILE_BASIC_INFO, basic), (self.FILE_STANDARD_INFO, standard)):
            if not self.kernel.GetFileInformationByHandleEx(handle, kind, ctypes.byref(info), ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())

        class Stat:
            # Windows st_ctime can mean creation time. Use the handle's actual metadata change time.
            st_ctime_ns = (basic.changed - self.EPOCH_TICKS) * 100
            st_birthtime_ns = (basic.created - self.EPOCH_TICKS) * 100
            allocated_bytes = standard.allocation

            def __getattr__(self, key):
                return getattr(result, key)

        return Stat()

    def listdir(self, descriptor):
        return os.listdir(descriptor.path)

    def scandir(self, descriptor):
        return os.scandir(descriptor.path)

    def mkdir(self, name, *, dir_fd):
        os.mkdir(self._path(name, dir_fd))

    def unlink(self, name, *, dir_fd):
        os.unlink(self._path(name, dir_fd))

    def rmdir(self, name, *, dir_fd):
        os.rmdir(self._path(name, dir_fd))

    def link(self, source, target, *, src_dir_fd, dst_dir_fd, follow_symlinks=False):
        os.link(self._path(source, src_dir_fd), self._path(target, dst_dir_fd))

    def replace(self, source, target, *, src_dir_fd, dst_dir_fd):
        src = self._path(source, src_dir_fd)
        dst = self._path(target, dst_dir_fd)
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            if exc.winerror not in (5, 32):
                raise

        # MoveFileEx can reject a destination with an open reader even with FILE_SHARE_DELETE.
        # POSIX rename keeps that reader on the old file and publishes the new name atomically.
        dst = os.path.abspath(dst)
        size = len(dst.encode("utf-16-le"))

        class RenameInfo(ctypes.Structure):
            _fields_ = [
                ("flags", wintypes.DWORD),
                ("root", wintypes.HANDLE),
                ("length", wintypes.DWORD),
                ("name", wintypes.WCHAR * (size // 2 + 1)),
            ]

        flags = self.FILE_RENAME_REPLACE_IF_EXISTS | self.FILE_RENAME_POSIX_SEMANTICS
        info = RenameInfo(flags, None, size, dst)
        with self._checked(src, access=self.DELETE | self.FILE_READ_ATTRIBUTES) as handle:
            if not self.kernel.SetFileInformationByHandle(
                handle, self.FILE_RENAME_INFO_EX, ctypes.byref(info), ctypes.sizeof(info)
            ):
                raise ctypes.WinError(ctypes.get_last_error())

    def rename(self, source, target, *, src_dir_fd, dst_dir_fd):
        os.rename(self._path(source, src_dir_fd), self._path(target, dst_dir_fd))

    def utime(self, name, *, ns, dir_fd, follow_symlinks=False):
        class FileTime(ctypes.Structure):
            _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

        def timestamp(value):
            ticks = value // 100 + self.EPOCH_TICKS
            return FileTime(ticks & 0xFFFFFFFF, ticks >> 32)

        atime, mtime = map(timestamp, ns)
        with self._checked(self._path(name, dir_fd), access=0x180, allow_directory=True) as handle:
            if not self.kernel.SetFileTime(handle, None, ctypes.byref(atime), ctypes.byref(mtime)):
                raise ctypes.WinError(ctypes.get_last_error())
