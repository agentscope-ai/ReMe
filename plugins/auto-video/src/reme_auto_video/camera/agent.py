"""Sample a single local device only after explicit activation."""

from pydantic import Field

from reme_app import Ref, register
from reme.plugins.context.components.agent import PluginContextAgent
from reme.plugins.context.components.connector import MessageSettings
from reme.plugins.context.schema.inbox import AgentSettings

from ..video import VideoConnector
from . import media


class CameraControl(AgentSettings):
    enabled: bool = False


@register("camera")
class CameraAgent(PluginContextAgent):
    control_model = CameraControl


class CameraSettings(MessageSettings):
    ffmpeg: str = "ffmpeg"
    frame_interval_seconds: int = Field(default=10, ge=1)
    frames_per_batch: int = Field(default=6, ge=1, le=16)


@register("camera")
class CameraConnector(VideoConnector):
    recipient = Ref(CameraAgent)
    schedule = "auto-camera.collect_camera"
    settings_model = CameraSettings

    @property
    def sources(self):
        return {"default"}

    def capture(self, source):
        return media.capture(
            ffmpeg=self.settings.ffmpeg,
            frame_interval_seconds=self.settings.frame_interval_seconds,
            frames_per_batch=self.settings.frames_per_batch,
        )
