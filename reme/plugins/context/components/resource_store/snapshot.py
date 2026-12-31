"""Retain display snapshots by their last observation."""

import asyncio
import json
from hashlib import sha256
from time import time

from pydantic import Field

from reme_app import Settings, register
from reme.core.schema.file_path import validate_portable_filename
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.runtime.records import encode_record, existing, save

from .base import BaseResourceStore, check_writes, cutoff_time, publish_images


class SnapshotSettings(Settings):
    ttl_days: int | None = Field(default=3, gt=0, strict=True)


@register("snapshot")
class SnapshotStore(BaseResourceStore):
    settings_model = SnapshotSettings

    def _init(self):
        validate_portable_filename(self.name)
        self.ttl_days = self.settings.ttl_days
        self._mutex = asyncio.Lock()

    async def _start(self):
        self.folder = self.resource.child(self.name)
        self.scope = CallScope([self.folder], [self.folder])
        self.checkpoint = self.folder.child("cursor.json")

    async def record(self, scope, samples):
        if not samples or len(samples) > 64 or not all(samples.values()):
            raise ValueError("Empty or oversized snapshot")
        async with self._mutex, self.file_system.files(scope=scope) as files:
            await files.mkdir(self.folder, parents=True)
            previous = await existing(files, self.checkpoint)
            state = json.loads(previous.data) if previous else {"devices": {}, "last_seen": {}}
            devices = {device: sha256(data).hexdigest() + ".png" for device, data in samples.items()}
            unique = {devices[key]: data for key, data in samples.items()}
            missing = {}
            for name, data in unique.items():
                try:
                    await files.read_image(self.folder.child(name), name.removesuffix(".png"))
                except FileSystemError as exc:
                    if exc.code != "not_found":
                        raise
                    missing[self.folder.child(name)] = data

            now = time()
            seen = state["last_seen"]
            for path in missing:
                seen[path.name] = now
            # Plan both checkpoint writes before publishing a single image.
            # Only the final checkpoint acknowledges the new device samples.
            reservation = encode_record(state) if missing else b""
            seen.update(dict.fromkeys(seen.keys() & unique.keys(), now))
            final = {"devices": devices, "last_seen": seen}
            check_writes(files, len(reservation), len(encode_record(final)), *(len(data) for data in missing.values()))
            created = set()
            if missing:
                previous, created = await publish_images(
                    files, self.checkpoint, previous, reservation, missing, field="last_seen"
                )
                for path in missing:
                    if path.name not in created:
                        seen.pop(path.name, None)
            items = [
                {"device": device, "path": str(self.folder.child(name))}
                for device, name in devices.items()
                if state["devices"].get(device) != name or name in created
            ]
            await save(files, self.checkpoint, final, previous)
            return items

    async def cleanup(self, scope):
        cutoff = cutoff_time(self.ttl_days)
        if cutoff is None:
            return []
        async with self._mutex:
            async with self.file_system.files(scope=scope) as files:
                previous = await existing(files, self.checkpoint)
            if not previous:
                return []
            state = json.loads(previous.data)
            seen = state["last_seen"]
            owned = set(seen)
            deleted = await self.expire_images(scope, self.folder, seen, cutoff)
            expired = owned - seen.keys()
            state["devices"] = {k: v for k, v in state["devices"].items() if v not in expired}
            async with self.file_system.files(scope=scope) as files:
                await save(files, self.checkpoint, state, previous)
        return deleted
