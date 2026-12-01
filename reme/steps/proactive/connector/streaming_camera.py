"""Collect video-only windows from one configured local camera."""

from contextlib import aclosing
from pathlib import Path
import re
from sys import platform

from ._video_capture import CapturedWindow, MediaDisconnectedError, VideoCaptureOptions, capture_windows
from .base import BaseConnectorStep
from ....core.registry import R
from ....schema.resource_metadata import RESOURCE_METADATA_FILENAME
from ....utils.files.workspace_files import WorkspaceFiles


def camera_input(device):
    """Select a video device without probing the host or requesting a microphone."""
    if not device:
        device = {"darwin": "default", "linux": "/dev/video0"}.get(platform, "")
    if platform == "linux" and re.fullmatch(r"/dev/video(?:0|[1-9][0-9]*)", device):
        return ["-f", "v4l2", "-i", device]
    if device and device.isprintable() and device == device.strip() and not re.search(r"[:=/\\]", device):
        if platform == "win32":
            return ["-f", "dshow", "-i", f"video={device}"]
        # AVFoundation also assigns video indices to screens; use a camera name or "default".
        if platform == "darwin" and not re.match(r"[+-]?[0-9]|Capture\s*screen|none|default.", device):
            return ["-f", "avfoundation", "-framerate", "30", "-i", f"{device}:none"]
    raise ValueError("Invalid local video device for this platform")


class _CameraOptions(VideoCaptureOptions):
    device: str = ""

    def input_stream_args(self):
        # Independently decodable JPEG frames support time-based segmentation of raw device video.
        return [
            *camera_input(self.device),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"fps={max(1, self.sample_fps)}",
            "-c:v",
            "mjpeg",
        ]


@R.register("streaming_camera_step")
class StreamingCameraStep(BaseConnectorStep):
    """Publish sampled camera frames through the preset collector's ordinary delivery journal."""

    source = "streaming_camera"
    enabled_by_default = False
    description = "Sampled frames from the local camera, with capture times."
    _window: CapturedWindow

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.options = _CameraOptions.model_validate(kwargs)

    async def execute(self):
        if not await self.load_control():
            self.context.response.answer = {"skipped": "paused", "connector_job": self.connector_job}
            return self.context.response
        root = self.resource_target()[0].parent.parent
        self.require_paths(root)
        if self.runtime_names:
            self.require_paths(WorkspaceFiles(self.workspace_path).path(self.config_value("reme_agent_dir")))
        if not await self.flush_deliveries(root):
            return self.context.response
        root.mkdir(parents=True, exist_ok=True)
        async with aclosing(capture_windows(options=self.options, directory=root)) as windows:
            async for self._window in windows:
                if not await self.load_control():
                    return self.context.response
                target, _ = self.resource_target()
                await self._collect(target, self._window.started_at)
                if self.runtime_names and not await self.deliver_resource(target / RESOURCE_METADATA_FILENAME):
                    return self.context.response
        raise MediaDisconnectedError("Local camera stopped providing video")

    def collect(self, directory: Path) -> list[dict]:
        """Move one closed window into the resource package before the base collector publishes it."""
        window = self._window
        files = WorkspaceFiles(self.workspace_path)
        entries = list(window.frame_entries(files, self.options.max_frame_bytes))
        frames = files.checked(window.directory / "frames")
        frames.rename(files.checked(directory / "frames"))
        window.directory.rmdir()
        return entries
