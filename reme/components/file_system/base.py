"""Scoped file operations common to all FileSystem backends."""

from abc import abstractmethod
from contextlib import AbstractAsyncContextManager

from ...core.component import BaseComponent
from ...enumeration import ComponentEnum
from ...schema.file_path import PathRestrictions, RemePath
from ...schema.file_system_config import FileSystemConfig
from ...schema.python_execution import PythonRequest
from ...schema.shell import (
    EditRequest,
    PatchRequest,
    ReadRequest,
    ShellRequest,
    ViewImageRequest,
    WriteRequest,
)
from ..storage import BaseStorage, LocalStorage
from .runtime.context import CallScope, intersect_paths


class BaseFileSystem(BaseComponent):
    """Validate requests and expose each volume's permissions and limits."""

    rebuild_on_dependency_change = True
    config_model = FileSystemConfig
    component_type = ComponentEnum.FILE_SYSTEM

    def __init__(self, *, name=None, backend="base", storage="local", app_context=None, **kwargs):
        super().__init__(name=name, backend=backend, app_context=app_context)
        injected = isinstance(storage, BaseStorage)
        storage_name = storage.name if injected else storage
        config = self.config = self.config_model(storage=storage_name, **kwargs)
        self.storage = (
            storage
            if injected
            else self.bind(
                storage_name,
                BaseStorage,
                default_factory=LocalStorage if storage_name == "local" else None,
                optional=False,
            )
        )
        self.shell_config = config.shell
        self.python_config = config.python
        self.limits = config.limits
        self.read_only = config.read_only
        self.default_root = RemePath()
        app_config = app_context.app_config if app_context else None
        self.index_dir = RemePath.from_relative(app_config.index_dir if app_config else "indexes")
        storage_dir = RemePath.from_relative(app_config.storage_dir if app_config else "storage")
        self.derived_dirs = (self.index_dir, storage_dir)

    @property
    def grant_key(self):
        """Identify the logical volume independently of ephemeral runtime handles."""
        location = getattr(self.storage.config, "path", getattr(self.storage, "database", ""))
        return f"{self.name}/{self.storage.backend}/{self.storage.name}/{location}"

    async def prepare_workspace(self, config) -> None:
        """Initialize the application's writable directories using the configured backend."""
        if self.read_only:
            return
        paths = tuple(
            RemePath.from_relative(getattr(config, key))
            for key in ("daily_dir", "digest_dir", "resource_dir", "project_dir")
        )
        async with self.files(scope=CallScope(paths, paths)) as files:
            for path in paths:
                await files.mkdir(path, parents=True)

    async def map_workspace_paths(self, allowed_paths):
        if not isinstance(allowed_paths, PathRestrictions):
            return await self.storage.map_workspace_paths(allowed_paths)
        limits = None
        for source in allowed_paths.sources:
            grants = await self.map_workspace_paths(source)
            limits = grants if limits is None else intersect_paths(limits, grants)
        return limits

    @property
    @abstractmethod
    def command_names(self) -> frozenset[str]:
        """Commands enabled for this volume."""

    @property
    def exposed_ops(self) -> frozenset[str]:
        return frozenset(self.python_config.exposed_ops)

    @abstractmethod
    def subscribe(self, *, kinds, source_dirs, enqueue):
        """Subscribe to committed changes and return an unsubscribe callback."""

    @abstractmethod
    def files(self, *, scope: CallScope) -> AbstractAsyncContextManager:
        """Open a restricted session for a single caller."""

    @abstractmethod
    async def _run_call(self, kind, request, scope):
        """Execute a validated request within its scope and deadline."""

    async def view_image(self, request: ViewImageRequest, *, scope: CallScope):
        return await self._run_call("view_image", ViewImageRequest.model_validate(request), scope)

    async def read(self, request: ReadRequest, *, scope: CallScope):
        return await self._run_call("read", ReadRequest.model_validate(request), scope)

    async def write(self, request: WriteRequest, *, scope: CallScope):
        return await self._run_call("write", WriteRequest.model_validate(request), scope)

    async def apply_patch(self, request: PatchRequest, *, scope: CallScope):
        return await self._run_call("apply_patch", PatchRequest.model_validate(request), scope)

    async def edit(self, request: EditRequest, *, scope: CallScope):
        return await self._run_call("edit", EditRequest.model_validate(request), scope)

    async def shell(self, request: ShellRequest, *, scope: CallScope):
        return await self._run_call("shell", ShellRequest.model_validate(request), scope)

    async def python(self, request: PythonRequest, *, scope: CallScope):
        return await self._run_call("python", PythonRequest.model_validate(request), scope)
