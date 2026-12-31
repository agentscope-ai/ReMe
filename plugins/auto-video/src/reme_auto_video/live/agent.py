"""One live agent for a workspace's independently controlled rooms."""

import os
from asyncio import sleep
from contextlib import aclosing
from datetime import UTC, datetime

from pydantic import Field, model_validator

from reme_app import FlowError, Ref, register
from reme_app.schema import Actions
from reme.core import BaseStep
from reme.core.tools import current_run
from reme.plugins.context.components.agent import PluginContextAgent
from reme.plugins.context.components.connector import MessageSettings
from reme.plugins.context.schema.inbox import AgentSettings

from ..video import VideoConnector
from . import asr, media

_FAST_RETRIES = 3


class Rooms(AgentSettings):
    sources: dict[str, bool] = Field(default_factory=dict)


@register("live")
class LiveAgent(PluginContextAgent):
    control_model = Rooms


class LiveSettings(MessageSettings):
    allowed_providers: list[str] = [media.PROVIDER]
    segment_seconds: int = Field(default=120, ge=1, le=240)
    frame_interval_seconds: int = Field(default=10, ge=1)
    ffmpeg: str = "ffmpeg"
    transcribe_audio: bool = True
    asr_model: str = "qwen-audio-3.1-asr-flash"
    asr_base_url: str = "https://dashscope.aliyuncs.com/api/v1"

    @model_validator(mode="after")
    def frame_count(self):
        if self.segment_seconds > self.frame_interval_seconds * media.MAX_FRAMES:
            raise ValueError(f"Sample at most {media.MAX_FRAMES} frames per segment")
        return self


@register("live")
class LiveConnector(VideoConnector):
    recipient = Ref(LiveAgent)
    schedule = "auto-live.collect_live"
    settings_model = LiveSettings

    @property
    def sources(self):
        if media.PROVIDER not in self.settings.allowed_providers:
            return set()
        return {url for url, enabled in self.recipient.control.settings.sources.items() if enabled}

    async def capture(self, source):
        attempts = 0
        while True:
            stream = media.capture(
                source,
                ffmpeg=self.settings.ffmpeg,
                segment_seconds=self.settings.segment_seconds,
                frame_interval_seconds=self.settings.frame_interval_seconds,
            )
            try:
                async with aclosing(stream):
                    async for window in stream:
                        attempts = 0
                        yield window
                    raise RuntimeError("Live media ended")
            except Exception as exc:
                self.errors[source] = type(exc).__name__
                attempts += 1
                if attempts == _FAST_RETRIES + 1:
                    now = datetime.now(UTC)
                    yield now, now, [], None
                await sleep(1 if attempts <= _FAST_RETRIES else 60)

    async def annotate(self, audio):
        if not self.settings.transcribe_audio:
            return {"status": "disabled"}
        try:
            return await asr.transcribe(
                audio,
                api_key=os.environ["DASHSCOPE_API_KEY"],
                base_url=self.settings.asr_base_url,
                model=self.settings.asr_model,
            )
        except Exception as exc:
            self.logger.warning(f"Live transcription failed ({type(exc).__name__})")
            return {"status": "failed", "error": type(exc).__name__}


@register("manage_live_sources")
class ManageLiveSources(BaseStep):
    connector = Ref(LiveConnector)
    input_model = Actions("LiveSources", list={}, set={"url": str, "enabled": bool}, remove={"url": str})

    async def execute(self, ctx):
        if self.allowed_paths(ctx) is not None or current_run(ctx):
            raise FlowError("forbidden", "Managing sources requires the full workspace")
        req, connector = ctx.request, self.connector
        control = connector.recipient.control
        if req.action != "list":
            try:
                url = media.normalize_url(req.url)
            except ValueError as exc:
                raise FlowError("invalid_request", str(exc)) from exc
            if req.action == "set" and req.enabled and media.PROVIDER not in connector.settings.allowed_providers:
                raise FlowError("forbidden", "Provider is disabled")

            def change(settings):
                if req.action == "remove":
                    settings.sources.pop(url, None)
                else:
                    settings.sources[url] = req.enabled

            async with control.lock:
                await control.update_locked(change)
            if url not in connector.sources:
                await connector.stop(url)
        running = {url for url, task in connector.workers.items() if not task.done()} & connector.active
        return [
            {"url": url, "enabled": enabled, "running": url in running, "error": connector.errors.get(url)}
            for url, enabled in control.settings.sources.items()
        ]
