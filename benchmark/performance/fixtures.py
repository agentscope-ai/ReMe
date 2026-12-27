"""Isolated stores with grants limited to the synthetic project."""

from contextlib import asynccontextmanager

from reme import ReMe
from reme.core.schema import BackendPath
from reme.plugins.file_system import CallScope, FileSystem
from reme.plugins.file_system.components.storage import LocalStorage, SQLiteStorage

BACKENDS = (LocalStorage, SQLiteStorage)
ROOT = BackendPath(("project",))


@asynccontextmanager
async def project(backend, workspace):
    context = ReMe(plugins=[], workspace={"root": str(workspace)})
    scope = CallScope(read_paths=["remefs://project"], write_paths=["remefs://project"])
    storage = backend()
    storage.app = context
    fs = FileSystem(storage=storage)
    fs.app = context
    async with storage, fs:
        await storage.mkdir(ROOT)
        yield fs, scope
