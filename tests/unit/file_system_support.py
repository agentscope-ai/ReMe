"""Assemble real storage and filesystem components in an isolated workspace."""

from contextlib import asynccontextmanager

from reme.components.file_system import FileSystem
from reme.components.storage import LocalStorage


@asynccontextmanager
async def open_filesystem(storage_type=LocalStorage, *, app_context, storage_options=None, **options):
    async with storage_type(app_context=app_context, **(storage_options or {})) as storage:
        async with FileSystem(app_context=app_context, storage=storage, **options) as fs:
            yield fs
