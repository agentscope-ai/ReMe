"""Isolated stores with grants limited to the synthetic project."""

from contextlib import asynccontextmanager

from reme import ReMe
from reme.core.schema import BackendPath
from reme.plugins.file_system import CallScope, FileSystem
from reme.plugins.file_system.components.storage import LocalStorage, SQLiteStorage

BACKENDS = {LocalStorage: "local", SQLiteStorage: "sqlite_default"}
ROOT = BackendPath(("project",))


@asynccontextmanager
async def mounted_storage(backend, workspace):
    """Start only the selected storage graph. The measured service owns the workspace lock."""
    host = ReMe(
        plugins=["file-system"],
        workspace={"root": str(workspace)},
        components={"storage": {"sqlite_default": {"backend": "sqlite"}}},
        lazy_components=True,
    )
    try:
        yield await host.graph.get("storage", BACKENDS[backend])
    finally:
        await host.graph.close()


@asynccontextmanager
async def project(backend, workspace):
    scope = CallScope(read_paths=["remefs://project"], write_paths=["remefs://project"])
    async with mounted_storage(backend, workspace) as storage, FileSystem(refs={"storage": storage}) as fs:
        await storage.mkdir(ROOT)
        yield fs, scope
