"""Connection, path policy and optimistic mutations shared by SSH and SFTP."""

import asyncio
import importlib
from abc import abstractmethod
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from reme.core.schema.file_path import BackendPath, portable_filename_key
from reme.core.schema.file_system_error import FileSystemError, UnsupportedFileType
from reme.plugins.file_system.schema.storage import (
    BackendMutationReceipt,
    StorageOperations,
    content_size,
    content_token,
)
from reme.plugins.file_system.schema.storage_config import SSHStorageConfig

from .base import BaseStorage, WriteContent


class RemoteStorage(BaseStorage):
    settings_model = SSHStorageConfig
    # A remote read can require a second pass, and both write guards can reread the target.
    record_read_passes = (2, 2)
    guarantees = StorageOperations(
        exclusive_create=True,
        atomic_replace=True,
        atomic_rename=True,
        condition_check="optimistic",
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._connection = None
        self._mutation_lock = asyncio.Lock()
        self._uploads: dict[str, BackendPath] = {}
        self._unremoved_uploads: set[str] = set()

    def _private(self, path, *, ancestors=False):
        for part in path.parts:
            name = part.casefold()
            if name in self._staging or name in self._unremoved_uploads:
                return True
        return self._reserved_path(path.parts, ancestors=ancestors)

    def _check_path(self, path, *, mutate=False):
        if not isinstance(path, BackendPath):
            raise TypeError("backend operations require BackendPath")
        if self._private(path, ancestors=mutate):
            raise FileSystemError("permission_denied", "reserved storage path")

    def _path(self, path):
        """Translate validated paths, including internal upload destinations."""
        return "/".join((self.config.path, *path.parts))

    async def _start(self):
        try:
            self._ssh = importlib.import_module("asyncssh")
        except ImportError as exc:
            raise FileSystemError(
                "missing_dependency", 'Run pip install "reme-ai[core]>=0.5" for SSH and SFTP storage'
            ) from exc
        config = self.config
        username, _, host = config.host.rpartition("@")
        options = {}
        if username:
            options["username"] = username
        if config.port:
            options["port"] = config.port
        if config.identity_file:
            options["client_keys"] = [str(Path(config.identity_file).expanduser())]
        if config.known_hosts:
            options["known_hosts"] = str(Path(config.known_hosts).expanduser())
        async with self._request():
            self._connection = await self._ssh.connect(host, **options)
            await self._prepare()
        if (await self.stat(BackendPath())).kind != "directory":
            raise FileSystemError("not_directory", "remote storage root must be an existing directory")

    async def _close(self):
        if self._connection is not None:
            connection, self._connection = self._connection, None
            connection.close()
            await connection.wait_closed()

    @asynccontextmanager
    async def _request(self):
        async with self._io_slots:
            try:
                async with asyncio.timeout(self.config.timeout_seconds):
                    yield
            except (OSError, self._ssh.Error) as exc:
                raise FileSystemError(self._error_code(exc), f"{self.backend} request failed: {exc}") from exc

    def _error_code(self, exc):
        return "io_error"

    @abstractmethod
    async def _prepare(self): ...

    @abstractmethod
    async def _stat(self, path): ...

    @abstractmethod
    async def _check_writable(self, path): ...

    def _staged_file(self, path):
        return path

    @abstractmethod
    def _upload(self, path, data): ...

    @abstractmethod
    async def _change(self, method, path, target=None, *, overwrite=False, times=None): ...

    @abstractmethod
    async def _replace(self, path, target, previous): ...

    async def stat(self, path):
        self._check_path(path)
        async with self._request():
            info = await self._stat(path)
        if info.kind not in ("file", "directory"):
            raise UnsupportedFileType("invalid_path", f"symlinks and special files are not allowed: {path}")
        return info

    async def _existing(self, path):
        try:
            return await self.stat(path)
        except FileSystemError as exc:
            if exc.code != "not_found":
                raise
            return None

    async def _check(self, path, *, expected_token=None, missing=False):
        info = await self._existing(path)
        if missing and info is not None:
            raise FileSystemError("already_exists", f"target exists: {path}")
        if expected_token is not None:
            token = info.change_token if info else None
            size = content_size(expected_token)
            if info and info.kind == "file" and token is None and size is not None and info.size in (None, size):
                await self._verify_content(info, size, expected_token)
            elif token != expected_token:
                raise FileSystemError("file_conflict", f"file changed: {path}")
        return info

    async def _read_once(self, path):
        async with self._reader(path) as read:
            while True:
                async with self._request():
                    chunk = await read(65536)
                if not chunk:
                    break
                yield chunk

    async def _verify_content(self, before, size, expected):
        """Reopen the path and compare the bytes, even when SFTP timestamps match."""
        charge = self._verification_budget.get()
        if charge:
            charge(size)
        digest = sha256()
        count = 0
        async with aclosing(self._read_once(before.path)) as stream:
            async for chunk in stream:
                count += len(chunk)
                if count > size:
                    raise FileSystemError("file_conflict", f"file grew: {before.path}")
                digest.update(chunk)
        if content_token(count, digest.hexdigest()) != expected or not before.same_observation(
            await self.stat(before.path)
        ):
            raise FileSystemError("file_conflict", f"file changed: {before.path}")

    async def read_bytes(self, path):
        before = await self.stat(path)
        if before.kind != "file":
            raise FileSystemError("is_directory", f"not a file: {path}")
        digest = sha256() if before.change_token is None else None
        size = 0
        async with aclosing(self._read_once(path)) as stream:
            async for chunk in stream:
                size += len(chunk)
                if digest is not None:
                    digest.update(chunk)
                yield chunk
        if before.size is not None and size != before.size:
            raise FileSystemError("file_conflict", f"file changed while reading: {path}")
        if digest is not None:
            await self._verify_content(before, size, content_token(size, digest.hexdigest()))
        elif not before.same_observation(await self.stat(path)):
            raise FileSystemError("file_conflict", f"file changed while reading: {path}")

    @abstractmethod
    def _reader(self, path): ...

    async def _commit(self, method, path, target=None, *, overwrite=False, times=None, publish=False, previous=None):
        changed = (target,) if publish else (path, target) if target else (path,)

        async def commit():
            async with self._request():
                if previous is not None and previous.needs_mode_restore:
                    await self._replace(path, target, previous)
                else:
                    await self._change(method, path, target, overwrite=overwrite, times=times)
            change_token = None
            if target or times:
                try:
                    change_token = (await self.stat(target or path)).change_token
                except FileSystemError as exc:
                    exc.details["changed_paths"] = list(changed)
                    raise
            return BackendMutationReceipt(changed, change_token, True)

        return await self._finish_io(commit())

    async def write_bytes(self, path, data, *, condition):
        self._check_path(path, mutate=True)

        async def check():
            info = await self._check(path, expected_token=condition.change_token, missing=condition.kind == "missing")
            if info and info.kind != "file":
                raise FileSystemError("is_directory", f"not a file: {path}")
            if info and condition.require_writable:
                self._check_distinct_files(condition.source_file_id, info.file_id)
                async with self._request():
                    await self._check_writable(path)
            return info

        content = WriteContent(data)
        with self._staging_name() as name:
            temp = BackendPath((*path.parts[:-1], name))
            # Register before opening the remote file, without locking the byte stream.
            async with self._mutation_lock:
                self._uploads[name] = path
            try:
                await check()
                async with self._upload(temp, content), self._mutation_lock:
                    previous = await check()
                    receipt = await self._commit(
                        "rename",
                        self._staged_file(temp),
                        path,
                        overwrite=condition.kind != "missing",
                        publish=True,
                        previous=previous,
                    )
                    if receipt.change_token is None:
                        return replace(receipt, change_token=content.token)
                    return receipt
            finally:
                del self._uploads[name]

    def _check_uploads(self, directory):
        parts = tuple(map(portable_filename_key, directory.parts))
        for target in self._uploads.values():
            if (
                len(target.parts) > len(parts)
                and tuple(map(portable_filename_key, target.parts[: len(parts)])) == parts
            ):
                raise FileSystemError("file_conflict", f"upload in progress under {directory}")

    async def _remove_if_present(self, method, path):
        try:
            async with self._request():
                await self._change(method, path)
        except FileSystemError as exc:
            if exc.code != "not_found":
                raise

    async def _discard_upload(self, path, *, published, created=True):
        staged = self._staged_file(path)
        try:
            if created and not published:
                await self._remove_if_present("unlink", staged)
            if staged != path:
                await self._remove_if_present("rmdir", path)
        except FileSystemError as exc:
            # Keep the entire staging tree private even if its parent moves later.
            name = path.parts[-1]
            self._unremoved_uploads.add(name)
            details = {"changed_paths": [self._uploads[name]]} if published else {}
            raise FileSystemError(exc.code, "cannot remove temporary upload", cleanup_failed=True, **details) from exc

    @asynccontextmanager
    async def _temporary(self, path):
        target = self._uploads[path.parts[-1]]
        published = True
        try:
            yield
        except BaseException as exc:
            published = isinstance(exc, FileSystemError) and target in exc.details.get("changed_paths", ())
            raise
        finally:
            if not published or self._staged_file(path) != path:
                await self._finish_io(
                    self._discard_upload(path, published=published), committed_paths=(target,) if published else ()
                )

    async def mkdir(self, path):
        self._check_path(path, mutate=True)
        async with self._mutation_lock:
            await self._check(path, missing=True)
            return await self._commit("mkdir", path)

    async def rename(self, src, dst, *, overwrite=False):
        self._check_path(src, mutate=True)
        self._check_path(dst, mutate=True)
        async with self._mutation_lock:
            source = await self.stat(src)
            if source.kind == "directory":
                self._check_uploads(src)
                self._check_uploads(dst)
            target = await self._existing(dst)
            if target is not None:
                self._check_rename_target(source, target, overwrite=overwrite)
            method = "rename_directory" if source.kind == "directory" else "rename"
            return await self._commit(method, src, dst, overwrite=overwrite)

    async def unlink(self, path, *, expected_token=None):
        self._check_path(path, mutate=True)
        async with self._mutation_lock:
            info = await self._check(path, expected_token=expected_token)
            if info is None:
                raise FileSystemError("not_found", f"missing path: {path}")
            if info.kind != "file":
                raise FileSystemError("is_directory", f"not a file: {path}")
            return await self._commit("unlink", path)

    async def rmdir(self, path):
        self._check_path(path, mutate=True)
        async with self._mutation_lock:
            self._check_uploads(path)
            if (await self.stat(path)).kind != "directory":
                raise FileSystemError("not_directory", f"not a directory: {path}")
            async with aclosing(self.iterdir(path)) as entries:
                if await anext(entries, None) is not None:
                    raise FileSystemError("not_empty", f"directory not empty: {path}")
            return await self._commit("rmdir", path)

    async def set_times(self, path, *, atime_ns=None, mtime_ns=None, expected_token=None):
        self._check_path(path, mutate=True)
        async with self._mutation_lock:
            info = await self._check(path, expected_token=expected_token)
            if info is None:
                raise FileSystemError("not_found", f"missing path: {path}")
            return await self._commit("set_times", path, times=(atime_ns, mtime_ns))
