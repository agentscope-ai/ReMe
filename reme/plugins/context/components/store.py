"""Scoped workspace stores manage the lifetime of their own artifacts."""

import json
import re
from abc import ABC, abstractmethod
from hashlib import sha256
from time import time

from reme.app import Ref
from reme.core.component import BaseComponent
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system import CallScope, FileSystem
from reme.plugins.file_system.runtime.records import encode_record, existing, save
from reme.plugins.file_system.schema.file_system import FileBlob


def cutoff_time(days):
    return None if days is None else time() - days * 86400


def check_writes(files, *sizes):
    """Reject known limits before publishing any part of the batch."""
    call = files.call
    if any(size > call.limits.max_file_bytes for size in sizes):
        raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
    if sum(sizes) + call.counts["max_total_write_bytes"] > call.limits.max_total_write_bytes:
        raise FileSystemError("limit_exceeded", "max_total_write_bytes exceeded")


async def publish_images(files, checkpoint, previous, reservation, missing, *, field):
    """Record cleanup ownership before publication, without advancing the reader."""
    token = await save(files, checkpoint, reservation, previous)
    previous = FileBlob.from_bytes(checkpoint, reservation, token)
    unclaimed = set(missing)
    try:
        for path, data in missing.items():
            try:
                await save(files, path, data, None)
            except BaseException as exc:
                if isinstance(exc, FileSystemError) and exc.code in ("already_exists", "file_conflict"):
                    # A concurrent writer owns the file even if the bytes match.
                    await files.read_image(path, sha256(data).hexdigest())
                    continue
                # The write may have succeeded before its acknowledgement was lost.
                if await files.exists(path):
                    unclaimed.remove(path)
                raise
            unclaimed.remove(path)
    finally:
        if unclaimed:
            record = json.loads(reservation)
            for path in unclaimed:
                record[field].pop(path.name, None)
            data = encode_record(record)
            token = await save(files, checkpoint, data, previous)
            previous = FileBlob.from_bytes(checkpoint, data, token)
    return previous, {path.name for path in missing.keys() - unclaimed}


class BaseResourceStore(BaseComponent, ABC):
    component_type = "resource_store"
    file_system = Ref(FileSystem)
    scope: CallScope

    @property
    def resource(self):
        return self.workspace_dirs.workspace_path("resource_dir")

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
                    if not blob.change_token or sha256(blob.data).hexdigest() != name.split(".")[0]:
                        continue
                    await files.unlink(path, expected_token=blob.change_token)
                    deleted.append(str(path))
            del seen[name]
        return deleted

    @abstractmethod
    async def cleanup(self, scope: CallScope) -> list[str]:
        """Remove verified expired artifacts and report their workspace paths."""
