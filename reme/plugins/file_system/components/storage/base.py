"""Storage lifecycle, root-relative I/O and shared mutation coordination."""

import asyncio
from abc import abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import cached_property, partial
from hashlib import sha256
from uuid import uuid4
from weakref import WeakValueDictionary

from reme.app.utils.concurrency import finish_cleanup
from reme.core.component import BaseComponent
from reme.core.constants import WORKSPACE_LOCK_FILE
from reme.core.schema.file_path import BackendPath, portable_filename_key
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.schema.storage import (
    MUTATION_KINDS,
    BackendMutationReceipt,
    ByteSource,
    FileStat,
    StorageOperations,
    UnsupportedEntry,
    WriteCondition,
    content_token,
)
from reme.plugins.file_system.schema.storage_config import StorageConfig


class WriteContent:
    """Derive a receipt from the bytes sent to storage, never by reopening a published path."""

    def __init__(self, data: ByteSource):
        self.data = data
        self.size = 0
        self.digest = None

    async def __aiter__(self):
        if isinstance(self.data, bytes):
            yield self.data
            return
        self.digest = sha256()
        async for chunk in self.data:
            self.size += len(chunk)
            self.digest.update(chunk)
            yield chunk

    @property
    def token(self):
        if isinstance(self.data, bytes):
            return content_token(len(self.data), sha256(self.data).hexdigest())
        return content_token(self.size, self.digest.hexdigest())


class BaseStorage(BaseComponent):
    component_type = "storage"
    settings_model = StorageConfig
    guarantees = StorageOperations()
    # Full reads per record load and conditional replacement, including verification.
    record_read_passes = (1, 0)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        supported = frozenset(
            name for name in MUTATION_KINDS if getattr(type(self), name) is not getattr(BaseStorage, name)
        )
        self._capabilities = replace(self.guarantees, supported=supported)
        self.config = self.settings
        self._io_slots = asyncio.Semaphore(self.config.max_concurrent_operations)
        self._verification_budget = ContextVar("verification_budget", default=None)
        self._executor = None
        # File systems sharing this storage must serialize publication and cleanup.
        self.resource_lock = asyncio.Lock()
        self.update_locks = WeakValueDictionary()
        self.subscriptions = set()
        self._staging: set[str] = set()

    def _private_roots(self):
        dirs = self.workspace_dirs
        return WORKSPACE_LOCK_FILE, dirs.agent_dir, dirs.storage_dir

    @cached_property
    def _reserved(self):
        return tuple(tuple(portable_filename_key(name).split("/")) for name in self._private_roots())

    def _reserved_path(self, parts, *, ancestors: bool) -> bool:
        """Hide private workspace trees and prevent moving or removing their parents."""
        path = tuple(map(portable_filename_key, parts))
        return any(path[: len(root)] == root or (ancestors and root[: len(path)] == path) for root in self._reserved)

    @contextmanager
    def _staging_name(self):
        """Keep unfinished writes private without reserving user filenames by prefix."""
        name = ".reme-" + uuid4().hex
        self._staging.add(name)
        try:
            yield name
        finally:
            self._staging.remove(name)

    @property
    def capabilities(self) -> StorageOperations:
        return self._capabilities

    @asynccontextmanager
    async def verification_budget(self, charge):
        """Charge backend verification reads to the caller, including in child tasks."""
        token = self._verification_budget.set(charge)
        try:
            yield
        finally:
            self._verification_budget.reset(token)

    async def map_workspace_paths(self, allowed):
        return None if allowed is None else ()

    async def _io(self, function, *args):
        async with self._io_slots:
            work = (
                asyncio.to_thread(function, *args)
                if self._executor is None
                else asyncio.get_running_loop().run_in_executor(self._executor, partial(function, *args))
            )
            return await self._finish_io(work)

    @staticmethod
    async def _finish_io(work, *, committed_paths=()):
        """Keep confirmed writes when cancellation overlaps the receipt or a post-write error."""
        task = asyncio.ensure_future(work)
        try:
            return await finish_cleanup(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            error = task.exception()
            if isinstance(error, FileSystemError) and error.details.get("changed_paths"):
                raise error
            if error is None:
                receipt = task.result()
                if isinstance(receipt, BackendMutationReceipt):
                    committed_paths = receipt.changed_paths
                if committed_paths:
                    raise FileSystemError(
                        "cancelled", "mutation completed during cancellation", changed_paths=list(committed_paths)
                    ) from None
            raise

    @abstractmethod
    async def stat(self, path: BackendPath) -> FileStat[BackendPath]:
        raise NotImplementedError

    @abstractmethod
    def iterdir(self, path: BackendPath) -> AsyncIterator[FileStat[BackendPath] | UnsupportedEntry]:
        raise NotImplementedError

    @abstractmethod
    def read_bytes(self, path: BackendPath) -> AsyncIterator[bytes]:
        raise NotImplementedError

    async def read_small_files(self, paths, *, file_limit, byte_limit):
        """Read a bounded prefix in order. Leave large files and unsupported backends to read_bytes."""
        # A backend overriding the streaming read must explicitly opt into bulk reads.
        if "_read_small" not in type(self).__dict__:
            return []
        return await self._io(self._read_group, paths, file_limit, byte_limit)

    def _read_group(self, paths, file_limit, remaining):
        results = []
        for path in paths:
            try:
                data = self._read_small(path, min(file_limit, remaining))
            except FileSystemError as exc:
                # Deliver earlier files before reporting the first failure.
                results.append(exc)
                break
            if data is None:
                break
            results.append(data)
            remaining -= len(data)
        return results

    async def write_bytes(
        self, path: BackendPath, data: ByteSource, *, condition: WriteCondition
    ) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def mkdir(self, path: BackendPath) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    @staticmethod
    def _check_distinct_files(source_id, target_id):
        if source_id is not None and source_id == target_id:
            raise FileSystemError("same_file", "source and destination are the same file")

    def _check_rename_target(self, source, target, *, overwrite):
        """Check an existing destination while holding the backend's mutation lock or transaction."""
        if overwrite and source.kind != target.kind:
            code = "is_directory" if target.kind == "directory" else "not_directory"
            raise FileSystemError(code, "cannot replace a file with a directory or vice versa")
        if not overwrite or target.kind == "directory":
            raise FileSystemError("already_exists", "target already exists")
        self._check_distinct_files(source.file_id, target.file_id)

    async def rename(self, src: BackendPath, dst: BackendPath, *, overwrite=False) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def unlink(self, path: BackendPath, *, expected_token=None) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def rmdir(self, path: BackendPath) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def set_times(self, path, **kwargs):
        raise FileSystemError("unsupported_operation", "backend does not support timestamp updates")

    async def append_bytes(self, path, data, *, condition):
        raise FileSystemError("unsupported_operation", "storage does not support native append")
