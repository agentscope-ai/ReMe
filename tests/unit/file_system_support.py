"""Assemble real storage and filesystem components in an isolated workspace."""

from base64 import b64decode
from contextlib import asynccontextmanager

from reme.components.file_system import FileSystem
from reme.components.storage import LocalStorage

# Small enough to pass through the engine unchanged, even when stored without a PNG extension.
PNG_3X2 = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGMQaPgHQQxwFgBXyAlV9mmW3QAAAABJRU5ErkJggg=="
)


@asynccontextmanager
async def open_filesystem(storage_type=LocalStorage, *, app_context, storage_options=None, **options):
    async with storage_type(app_context=app_context, **(storage_options or {})) as storage:
        async with FileSystem(app_context=app_context, storage=storage, **options) as fs:
            yield fs
