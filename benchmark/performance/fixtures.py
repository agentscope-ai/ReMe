"""Isolated stores with grants limited to the synthetic project."""

from contextlib import asynccontextmanager

from reme import ReMe
from reme.plugins.file_system import CallScope, FileSystem
from reme.plugins.file_system.storage import LocalStorage, SQLiteStorage
from reme.schema.file_path import BackendPath

BACKENDS = (LocalStorage, SQLiteStorage)
ROOT = BackendPath(("project",))


@asynccontextmanager
async def project(backend, workspace):
    context = ReMe(plugins=[], workspace={"root": str(workspace)})
    scope = CallScope(read_paths=["remefs://project"], write_paths=["remefs://project"])
    async with backend(app_context=context) as storage, FileSystem(app_context=context, storage=storage) as fs:
        await storage.mkdir(ROOT)
        yield fs, scope
