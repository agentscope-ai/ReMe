"""Storage lifecycle, root-relative I/O and shared mutation coordination."""

import asyncio
from abc import abstractmethod
from collections.abc import AsyncIterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from uuid import uuid4
from weakref import WeakValueDictionary

from ...core.component import BaseComponent
from ...enumeration import ComponentEnum
from ...schema.file_path import BackendPath
from ...schema.file_system_error import FileSystemError
from ...schema.storage import (
    MUTATION_KINDS,
    BackendFileInfo,
    BackendMutationReceipt,
    ByteSource,
    StorageOperations,
    WriteCondition,
)
from ...schema.storage_config import StorageConfig
from ...utils.concurrency import finish_cleanup


class BaseStorage(BaseComponent):
    component_type = ComponentEnum.STORAGE
    config_model = StorageConfig
    guarantees = StorageOperations()
    coarse_file_versions = False

    def __init__(self, *, name=None, backend="", app_context=None, **settings):
        super().__init__(name=name, backend=backend, app_context=app_context)
        supported = frozenset(
            name for name in MUTATION_KINDS if getattr(type(self), name) is not getattr(BaseStorage, name)
        )
        self._capabilities = replace(self.guarantees, supported=supported)
        self.config = self.config_model.model_validate(settings)
        self._io_slots = asyncio.Semaphore(self.config.max_concurrent_operations)
        self._executor = None
        self.update_locks = WeakValueDictionary()
        self.subscriptions = set()
        self._staging: set[str] = set()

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

    async def map_workspace_paths(self, allowed):
        return None if allowed is None else ()

    async def _io(self, function, *args):
        async with self._io_slots:
            work = (
                asyncio.to_thread(function, *args)
                if self._executor is None
                else asyncio.get_running_loop().run_in_executor(self._executor, partial(function, *args))
            )
            task = asyncio.ensure_future(work)
            try:
                return await finish_cleanup(task)
            except asyncio.CancelledError:
                if task.done() and not task.cancelled() and task.exception() is None:
                    receipt = task.result()
                    if isinstance(receipt, BackendMutationReceipt):
                        raise FileSystemError(
                            "cancelled",
                            "mutation completed during cancellation",
                            changed_paths=list(receipt.changed_paths),
                        ) from None
                raise

    @abstractmethod
    async def stat(self, path: BackendPath) -> BackendFileInfo:
        raise NotImplementedError

    @abstractmethod
    def iterdir(self, path: BackendPath) -> AsyncIterator[BackendFileInfo]:
        raise NotImplementedError

    @abstractmethod
    def read_bytes(self, path: BackendPath) -> AsyncIterator[bytes]:
        raise NotImplementedError

    async def write_bytes(
        self, path: BackendPath, data: ByteSource, *, condition: WriteCondition
    ) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def mkdir(self, path: BackendPath) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def rename(self, src: BackendPath, dst: BackendPath, *, overwrite=False) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def unlink(self, path: BackendPath, *, expected_version=None) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def rmdir(self, path: BackendPath) -> BackendMutationReceipt:
        raise FileSystemError("unsupported_operation", "storage does not support this operation")

    async def set_times(self, path, **kwargs):
        raise FileSystemError("unsupported_operation", "backend does not support timestamp updates")

    async def append_bytes(self, path, data, *, condition):
        raise FileSystemError("unsupported_operation", "storage does not support native append")
