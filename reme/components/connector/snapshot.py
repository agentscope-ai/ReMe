"""Capture only changed displays. Commit the new hashes after every PNG is safe."""

import asyncio
import json
from abc import abstractmethod
from hashlib import sha256

from ...core.registry import R
from ...schema.file_path import validate_portable_filename
from ..file_system.records import existing, save
from .base import BaseConnector, FetchRequest, Page


class SnapshotConnector(BaseConnector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        validate_portable_filename(self.name)

    @abstractmethod
    async def capture(self) -> dict[str, bytes]:
        """Read one complete PNG per display."""

    async def fetch(self, request):
        samples = await self.capture()
        if not samples or len(samples) > request.limit or not all(samples.values()):
            raise ValueError("Empty or oversized snapshot")
        previous = request.cursor or {}
        cursor = {key: sha256(data).hexdigest() for key, data in samples.items()}
        if cursor == previous:
            return None
        changed = [{"device": key, "png": data} for key, data in samples.items() if cursor[key] != previous.get(key)]
        return Page(changed, cursor)

    async def collect(self, files, folder):
        await files.mkdir(folder, parents=True)
        checkpoint = folder.child("cursor.json")
        previous = await existing(files, checkpoint)
        cursor = json.loads(previous.data) if previous else None
        page = await self.fetch(FetchRequest(cursor, limit=64))
        if not page:
            return []
        items = []
        for item in page.items:
            device, data = item["device"], item["png"]
            path = folder.child(page.next_cursor[device] + ".png")
            blob = await existing(files, path)
            if not blob:
                await save(files, path, data, None)
            elif blob.data != data:
                raise ValueError("Snapshot contents changed")
            items.append({"device": device, "path": str(path)})
        await save(files, checkpoint, page.next_cursor, previous)
        return items


@R.register("screen_capture")
class ScreenCaptureConnector(SnapshotConnector):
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
