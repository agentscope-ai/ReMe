"""Scoped workspace stores manage the lifetime of their own artifacts."""

import re
from abc import ABC, abstractmethod
from hashlib import sha256
from time import time

from ...core.component import BaseComponent
from ...enumeration import ComponentEnum
from ...schema.file_system import FileSystemError
from ..file_system import CallScope, FileSystem
from ..file_system.records import existing, save


def retention_days(days):
    if days is not None and (type(days) is not int or days < 1):
        raise ValueError("Expected a positive retention period or null")
    return days


def cutoff_time(days):
    return None if days is None else time() - days * 86400


async def save_image(files, path, data):
    """Create exclusively, or verify the bytes of a concurrent winner."""
    try:
        await save(files, path, data, None)
        return True
    except FileSystemError as exc:
        if exc.code not in ("already_exists", "file_conflict"):
            raise
    await files.read_image(path, sha256(data).hexdigest())
    return False


class BaseResourceStore(BaseComponent, ABC):
    component_type = ComponentEnum.RESOURCE_STORE
    rebuild_on_dependency_change = True
    scope: CallScope

    def __init__(self, *, file_system="default", **kwargs):
        super().__init__(**kwargs)
        self.file_system = self.bind(file_system, FileSystem, optional=False)
        self.resource = self.app_context.app_config.workspace_path("resource_dir")

    async def expire_images(self, scope, folder, seen, cutoff):
        """Prune only files recorded by this store whose contents still match their name."""
        deleted = []
        if cutoff is None:
            return deleted
        for name, stamp in list(seen.items()):
            if stamp > cutoff or not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|gif|webp)", name):
                continue
            path = folder.child(name)
            async with self.file_system.files(scope=scope) as files:
                blob = await existing(files, path)
                if blob:
                    if not blob.version or sha256(blob.data).hexdigest() != name.split(".")[0]:
                        continue
                    await files.unlink(path, version=blob.version)
                    deleted.append(str(path))
            del seen[name]
        return deleted

    @abstractmethod
    async def cleanup(self, scope: CallScope) -> list[str]:
        """Remove verified expired artifacts and report their workspace paths."""
