"""Directory-relative Windows I/O, pinning ancestors against rename and reparse swaps."""

import ctypes
import os
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass

from ....schema.file_system import FileSystemError


@dataclass
class Directory:
    path: str
    handle: int


class WindowsIO:
    O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK = 1 << 28, 1 << 29, 1 << 30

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
        self.kernel.SetFileTime.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

    def __getattr__(self, name):
        return getattr(os, name)

    def _path(self, path, parent):
        return os.path.join(parent.path, path) if parent is not None else os.fspath(path)

    def _handle(self, path, *, access=0x80, create=3, directory=False, share_delete=False):
        flags = 0x00200000 | (0x02000000 if directory else 0)  # OPEN_REPARSE_POINT | BACKUP_SEMANTICS
        handle = self.kernel.CreateFileW(path, access, 3 | (4 if share_delete else 0), None, create, flags, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        tag = (wintypes.DWORD * 2)()
        try:
            if not self.kernel.GetFileInformationByHandleEx(handle, 9, ctypes.byref(tag), ctypes.sizeof(tag)):
                raise ctypes.WinError(ctypes.get_last_error())
            if tag[0] & 0x400:
                raise FileSystemError("invalid_path", "reparse points are not allowed")
            return handle
        except BaseException:
            self.kernel.CloseHandle(handle)
            raise

    @contextmanager
    def _checked(self, path, *, access=0x80, directory=False):
        handle = self._handle(path, access=access, directory=directory)
        try:
            yield handle
        finally:
            self.kernel.CloseHandle(handle)

    def open(self, path, flags, mode=0o600, *, dir_fd=None):
        import msvcrt

        path = self._path(path, dir_fd)
        if flags & self.O_DIRECTORY:
            return Directory(path, self._handle(path, directory=True))
        write = bool(flags & (os.O_WRONLY | os.O_RDWR))
        access = 0x40000000 if write else 0x80000000
        create = 1 if flags & os.O_EXCL else 2 if flags & os.O_TRUNC else 4 if flags & os.O_CREAT else 3
        handle = self._handle(path, access=access, create=create, share_delete=write)
        try:
            descriptor = msvcrt.open_osfhandle(handle, (os.O_WRONLY if write else os.O_RDONLY) | os.O_BINARY)
        except BaseException:
            self.kernel.CloseHandle(handle)
            raise
        return descriptor

    def dup(self, descriptor):
        return Directory(descriptor.path, self._handle(descriptor.path, directory=True))

    def close(self, descriptor):
        if isinstance(descriptor, Directory):
            self.kernel.CloseHandle(descriptor.handle)
        else:
            os.close(descriptor)

    def stat(self, name, *, dir_fd=None, follow_symlinks=False):
        path = self._path(name, dir_fd)
        with self._checked(path, directory=True) as handle:
            result = os.stat(path, follow_symlinks=False)

            class StandardInfo(ctypes.Structure):
                _fields_ = [
                    ("allocation", ctypes.c_longlong),
                    ("size", ctypes.c_longlong),
                    ("links", wintypes.DWORD),
                    ("deleting", ctypes.c_ubyte),
                    ("directory", ctypes.c_ubyte),
                ]

            allocation = StandardInfo()
            if not self.kernel.GetFileInformationByHandleEx(
                handle, 1, ctypes.byref(allocation), ctypes.sizeof(allocation)
            ):
                raise ctypes.WinError(ctypes.get_last_error())

            class Stat:
                allocated_bytes = allocation.allocation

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
        os.replace(self._path(source, src_dir_fd), self._path(target, dst_dir_fd))

    def rename(self, source, target, *, src_dir_fd, dst_dir_fd):
        os.rename(self._path(source, src_dir_fd), self._path(target, dst_dir_fd))

    def utime(self, name, *, ns, dir_fd, follow_symlinks=False):
        class FileTime(ctypes.Structure):
            _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

        def timestamp(value):
            ticks = value // 100 + 116444736000000000
            return FileTime(ticks & 0xFFFFFFFF, ticks >> 32)

        atime, mtime = map(timestamp, ns)
        with self._checked(self._path(name, dir_fd), access=0x180, directory=True) as handle:
            if not self.kernel.SetFileTime(handle, None, ctypes.byref(atime), ctypes.byref(mtime)):
                raise ctypes.WinError(ctypes.get_last_error())
