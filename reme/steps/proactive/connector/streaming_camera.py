"""Sample one local macOS camera and publish batches of frames."""

import asyncio
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

from .base import BaseConnectorStep, connector_enabled
from ....core.registry import R
from ....schema.resource_metadata import RESOURCE_METADATA_FILENAME
from ....utils.async_utils import finish_cleanup
from ....utils.local_backend import LocalProcessBackend

_SIZE = (960, 540)
_FRAME_BYTES = _SIZE[0] * _SIZE[1] * 3
_CONTROL_INTERVAL = 0.5


def _camera_input():
    if sys.platform != "darwin":
        raise RuntimeError("Local camera capture requires macOS with FFmpeg AVFoundation support")
    return ["-f", "avfoundation", "-framerate", "30", "-i", "default:none"]


async def _diagnostic(reader):
    tail = b""
    while chunk := await reader.read(4096):
        tail = (tail + chunk)[-4096:]
    return tail.decode(errors="replace").strip()


@R.register("streaming_camera_step")
class StreamingCameraStep(BaseConnectorStep):
    """Keep a camera open while enabled and route snapshots to event tasks."""

    source = "streaming_camera"
    description = "Sampled frames from the local camera, with capture times."

    def __init__(self, frame_interval_seconds=5, frames_per_batch=4, ffmpeg="ffmpeg", **kwargs):
        super().__init__(**kwargs)
        if (
            type(frame_interval_seconds) not in (int, float)
            or not math.isfinite(frame_interval_seconds)
            or frame_interval_seconds <= 0
        ):
            raise ValueError("frame_interval_seconds must be positive and finite")
        if type(frames_per_batch) is not int or not 1 <= frames_per_batch <= 16:
            raise ValueError("frames_per_batch must be an integer between 1 and 16")
        self.frame_interval_seconds = frame_interval_seconds
        self.frames_per_batch = frames_per_batch
        self.ffmpeg = ffmpeg
        self._frames: list[tuple[bytes, datetime]] = []

    def _stopping(self):
        return self.context.stop_event is not None and self.context.stop_event.is_set()

    async def _wait_for_pause(self):
        while not self._stopping() and await connector_enabled(self, self.connector_job):
            await asyncio.sleep(_CONTROL_INTERVAL)

    async def execute(self):
        root = self.resource_target()[0].parent.parent
        self.require_paths(root)
        while not self._stopping():
            if not await self.load_control() or not await self.flush_deliveries(root):
                await asyncio.sleep(_CONTROL_INTERVAL)
                continue
            if await connector_enabled(self, self.connector_job) and not self._stopping():
                await self._capture()
        return self.context.response

    async def _capture(self):
        width, height = _SIZE
        filters = (
            f"fps=1/{self.frame_interval_seconds},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        )
        command = [
            self.ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            *_camera_input(),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            filters,
            "-c:v",
            "rawvideo",
            "-threads:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        runner = LocalProcessBackend()
        # pylint: disable=protected-access
        process = await runner._start_process(command, None, stdin=asyncio.subprocess.DEVNULL)
        diagnostics = asyncio.create_task(_diagnostic(process.stderr))
        sampling = asyncio.create_task(self._publish_batches(process.stdout))
        gate = asyncio.create_task(self._wait_for_pause())

        async def drain():
            await asyncio.wait({sampling})
            while await process.stdout.read(65536):
                pass
            await process.wait()

        async def close():
            sampling.cancel()
            gate.cancel()
            await runner._stop_process(process, asyncio.create_task(drain()))
            await asyncio.gather(sampling, gate, diagnostics, return_exceptions=True)

        failure = None
        try:
            done, _ = await asyncio.wait({sampling, gate}, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (asyncio.IncompleteReadError, TimeoutError) as exc:
            failure = exc
        finally:
            await finish_cleanup(close())
        if failure is not None:
            detail = diagnostics.result() or "no complete frame received"
            raise RuntimeError(f"Camera capture failed: {detail}") from failure

    async def _publish_batches(self, reader):
        while not self._stopping():
            self._frames = []
            for _ in range(self.frames_per_batch):
                async with asyncio.timeout(self.frame_interval_seconds + 10):
                    frame = await reader.readexactly(_FRAME_BYTES)
                self._frames.append((frame, datetime.now(timezone.utc)))
            if self._stopping() or not await self.load_control():
                return
            target, now = self.resource_target()
            await self._collect(target, now)
            if self.remote_client or self.runtime_names:
                if not await self.deliver_resource(target / RESOURCE_METADATA_FILENAME):
                    return

    def collect(self, directory: Path) -> list[dict]:
        """Write only the sampled frames in this batch."""
        from PIL import Image

        entries = []
        for index, (frame, captured_at) in enumerate(self._frames, start=1):
            name = f"{index:02d}.png"
            with Image.frombytes("RGB", _SIZE, frame) as image:
                image.save(directory / name)
            entries.append({"path": name, "captured_at": captured_at.isoformat()})
        return entries
