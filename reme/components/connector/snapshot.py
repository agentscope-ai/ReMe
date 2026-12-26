"""Capture each display independently and retain snapshots by their last observation."""

import asyncio
import json
from abc import abstractmethod
from hashlib import sha256
from time import time

from ...core.registry import R
from ...schema.file_path import validate_portable_filename
from ...schema.file_system import FileSystemError
from ..file_system import CallScope
from ..file_system.records import encode_record, existing, save
from .base import BaseConnector
from .store import BaseResourceStore, check_writes, cutoff_time, publish_images, retention_days


@R.register("snapshot")
class SnapshotStore(BaseResourceStore):
    def __init__(self, *, ttl_days=3, **kwargs):
        super().__init__(**kwargs)
        validate_portable_filename(self.name)
        self.folder = self.resource.child(self.name)
        self.scope = CallScope([self.folder], [self.folder])
        self.checkpoint = self.folder.child("cursor.json")
        self.ttl_days = retention_days(ttl_days)
        self._mutex = asyncio.Lock()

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


class BaseSnapshotConnector(BaseConnector):
    def __init__(self, *, store, **kwargs):
        super().__init__(store=store, store_type=SnapshotStore, **kwargs)

    @abstractmethod
    async def capture(self) -> dict[str, bytes]:
        """Read one complete PNG per display."""

    async def collect(self, scope):
        scope.require(self.store.folder, write=True)
        items = await self.store.record(scope, await self.capture())
        return {"created": len(items), "items": items}


@R.register("screen_capture")
class ScreenCaptureConnector(BaseSnapshotConnector):
    async def capture(self):
        return await asyncio.to_thread(self._capture)

    @staticmethod
    def _capture():
        import mss
        from mss.tools import to_png

        with mss.MSS() as capture:
            samples = {}
            for monitor in capture.monitors[1:]:
                device = str(monitor.get("unique_id") or (monitor["left"], monitor["top"]))
                if device in samples:
                    raise ValueError("ambiguous display identity")
                image = capture.grab(monitor)
                samples[device] = to_png(image.rgb, image.size)
            return samples
