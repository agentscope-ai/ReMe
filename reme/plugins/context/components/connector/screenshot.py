"""Capture each display independently."""

import asyncio
from abc import abstractmethod

from reme_app import Ref, register

from ..resource_store.snapshot import SnapshotStore
from .base import BaseConnector


class BaseSnapshotConnector(BaseConnector):
    store = Ref(SnapshotStore)

    @abstractmethod
    async def capture(self) -> dict[str, bytes]:
        """Read one complete PNG per display."""

    async def collect(self, scope):
        scope.require(self.store.folder, write=True)
        items = await self.store.record(scope, await self.capture())
        return {"created": len(items), "items": items}


@register("screen_capture")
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
