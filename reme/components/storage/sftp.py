"""SFTP-only storage. Never request a remote shell or exec channel."""

import stat
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from itertools import count

from ...core.registry import R
from ...schema.file_path import BackendPath
from ...schema.file_system_error import FileSystemError
from ...schema.storage import UnsupportedEntry, listed_child
from ...utils.concurrency import finish_cleanup
from ._remote import RemoteStorage, chunks
from .base import PosixFileInfo


@R.register("sftp")
class SFTPStorage(RemoteStorage):
    # Version tokens may coincide for external writes of equal length in one second.
    guarantees = replace(RemoteStorage.guarantees, coarse_file_versions=True)

    def __init__(self, *, backend="sftp", **kwargs):
        super().__init__(backend=backend, **kwargs)
        self._revisions = {}
        self._move_sequence = count(1)
        self._directory_moves = {}

    async def _prepare(self):
        self._client = await self._connection.start_sftp_client()

    def _error_code(self, exc):
        ssh = self._ssh
        for error, code in (
            (ssh.SFTPNoSuchFile, "not_found"),
            (ssh.SFTPNoSuchPath, "not_found"),
            (ssh.SFTPFileAlreadyExists, "already_exists"),
            (ssh.SFTPNotADirectory, "not_directory"),
            (ssh.SFTPFileIsADirectory, "is_directory"),
            (ssh.SFTPDirNotEmpty, "not_empty"),
            (ssh.SFTPPermissionDenied, "permission_denied"),
            (ssh.SFTPOpUnsupported, "unsupported_operation"),
        ):
            if isinstance(exc, error):
                return code
        return super()._error_code(exc)

    async def _checked(self, path, *, directory=False):
        name = self._path(path)
        parts = name.split("/")[1:]
        for i in range(1, len(parts) + int(directory)):
            attrs = await self._client.lstat("/" + "/".join(parts[:i]))
            if stat.S_ISLNK(attrs.permissions or 0):
                raise FileSystemError("invalid_path", "SFTP path contains a symlink")
            if not stat.S_ISDIR(attrs.permissions or 0):
                raise FileSystemError("not_directory", "expected an SFTP directory")
        return name

    def _info(self, path, attrs):
        mode = attrs.permissions or 0
        kind = "directory" if stat.S_ISDIR(mode) else "file" if stat.S_ISREG(mode) else "special"
        if stat.S_ISLNK(mode):
            kind = "symlink"
        # SFTP v3 has only second-resolution mtimes. Distinguish same-size writes by this instance.
        version = f"{attrs.size}:{attrs.mtime}:{attrs.mtime_ns}:{self._revisions.get(path, '')}"
        if self._directory_moves:
            # The most recent ancestor move also covers files never written through ReMe.
            moves = (self._directory_moves.get(path.parts[:i]) for i in range(1, len(path.parts)))
            latest = max(filter(None, moves), default=None)
            if latest:
                version += f":{latest[1]}"
        return PosixFileInfo(
            path,
            kind,
            attrs.size,
            datetime.fromtimestamp(attrs.mtime, timezone.utc) if attrs.mtime is not None else None,
            version,
            datetime.fromtimestamp(attrs.atime, timezone.utc) if attrs.atime is not None else None,
            mode=attrs.permissions,
            uid=attrs.uid,
            gid=attrs.gid,
        )

    async def _stat(self, path):
        return self._info(path, await self._client.lstat(await self._checked(path)))

    async def iterdir(self, path):
        self._check_path(path)
        async with self._request():
            name = await self._checked(path, directory=True)
            # Ask for raw names so decoding a single entry cannot close the cursor.
            entries = self._client.scandir(name.encode("utf-8"))
        try:
            while True:
                async with self._request():
                    entry = await anext(entries, None)
                if entry is None:
                    return
                if entry.filename in (b".", b".."):
                    continue
                child = listed_child(path, entry.filename)
                if isinstance(child, UnsupportedEntry):
                    yield child
                elif not self._private(child):
                    yield self._info(child, entry.attrs)
        finally:
            async with self._request():
                await entries.aclose()

    @asynccontextmanager
    async def _reader(self, path):
        async with self._request():
            handle = await self._client.open(await self._checked(path), "rb")
        try:
            yield handle.read
        finally:
            async with self._request():
                await handle.close()

    async def _check_writable(self, path):
        # Request write access alone. Neither create nor truncate the remote file.
        async with self._client.open(await self._checked(path), self._ssh.FXF_WRITE):
            pass

    def _staged_file(self, path):
        return path.child("data")

    @asynccontextmanager
    async def _upload(self, path, data):
        # A private directory lets us set the final mode before publishing the closed file.
        async with self._request():
            await self._client.mkdir(await self._checked(path), self._ssh.SFTPAttrs(permissions=0o700))
        try:
            async with self._request():
                name = await self._checked(self._staged_file(path))
                handle = await self._client.open(name, "xb", self._ssh.SFTPAttrs(permissions=0o600))
        except BaseException:
            await finish_cleanup(self._discard_upload(path, published=False, created=False))
            raise
        async with self._temporary(path):
            try:
                async for chunk in chunks(data):
                    async with self._request():
                        await handle.write(chunk)
            finally:
                async with self._request():
                    await handle.close()
            yield

    async def _replace(self, path, target, previous):
        async with self._client.open(await self._checked(path), self._ssh.FXF_WRITE) as handle:
            attrs = await handle.stat()
            mode = previous.replacement_mode(attrs.uid, attrs.gid)
            if mode is not None and (attrs.permissions is None or stat.S_IMODE(attrs.permissions) != mode):
                parent = await self._client.lstat(self._path(BackendPath(path.parts[:-1])))
                if not stat.S_ISDIR(parent.permissions or 0) or parent.permissions & 0o077 or parent.uid != attrs.uid:
                    raise FileSystemError("permission_denied", "SFTP staging directory is not private")
                await handle.chmod(mode)
        await self._change("rename", path, target, overwrite=True)

    async def _change(self, method, path, target=None, *, overwrite=False, times=None):
        name = await self._checked(path)
        client = self._client
        if method in ("rename", "rename_directory"):
            dst = await self._checked(target)
            rename = client.posix_rename if overwrite else client.rename
            await rename(name, dst)
            self._revisions[target] = uuid.uuid4().hex
            if method == "rename_directory":
                self._directory_moves[path.parts] = (next(self._move_sequence), uuid.uuid4().hex)
                self._directory_moves[target.parts] = (next(self._move_sequence), self._revisions[target])
        elif method == "set_times":
            attrs = await client.lstat(name)
            atime, mtime = times
            await client.utime(
                name,
                ns=(
                    atime if atime is not None else attrs.atime * 10**9,
                    mtime if mtime is not None else attrs.mtime * 10**9,
                ),
            )
            self._revisions[path] = uuid.uuid4().hex
            return
        elif method == "unlink":
            await client.remove(name)
        elif method == "rmdir":
            await client.rmdir(name)
        else:
            await client.mkdir(name)
        self._revisions.pop(path, None)
