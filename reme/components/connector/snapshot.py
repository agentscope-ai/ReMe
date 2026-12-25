"""Capture each display independently and retain snapshots by their last observation."""

import asyncio
import json
from abc import abstractmethod
from hashlib import sha256
from time import time

from ...core.registry import R
from ...schema.file_path import validate_portable_filename
from ...schema.file_system import FileBlob, FileSystemError
from ..file_system import CallScope
from ..file_system.records import existing, save
from .base import BaseConnector
from .store import BaseResourceStore, cutoff_time, retention_days, save_image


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
                    missing[name] = data

            # Track planned creations for cleanup. Refresh observations only after success.
            now = time()
            if missing:
                for name in missing:
                    state["last_seen"].setdefault(name, now)
                record = json.dumps(state).encode()
                version = await save(files, self.checkpoint, record, previous)
                previous = FileBlob(record, version, None)
            created = set()
            for name, data in missing.items():
                if await save_image(files, self.folder.child(name), data):
                    created.add(name)
            items = [
                {"device": device, "path": str(self.folder.child(name))}
                for device, name in devices.items()
                if state["devices"].get(device) != name or name in created
            ]
            state["last_seen"].update(dict.fromkeys(devices.values(), now))
            state["devices"] = devices
            await save(files, self.checkpoint, state, previous)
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
            deleted = await self.expire_images(scope, self.folder, seen, cutoff)
            state["devices"] = {k: v for k, v in state["devices"].items() if v in seen}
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
