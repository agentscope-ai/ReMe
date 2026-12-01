"""Capture a configured live stream and publish its media windows to a proactive task."""

import asyncio
from contextlib import aclosing
from datetime import datetime, timezone
from io import BytesIO
import math
import os
from pathlib import Path
import re
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4
import wave

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl

from ._video_capture import (
    MediaCaptureError,
    MediaDisconnectedError,
    MediaReadTimeout,
    VideoCaptureOptions,
    capture_windows,
    open_media,
)
from .base import BaseConnectorStep
from ...base_step import Ref
from ....components.asr import BaseASR
from ....components.proactive.connector import ConnectorManager
from ....core.registry import R
from ....enumeration import ComponentEnum
from ....utils.proactive_overview import notify_overview
from ....schema import ResourceMetadata
from ....schema.proactive_trace import SourceRef
from ....schema.resource_metadata import RESOURCE_METADATA_FILENAME
from ....schema.speech import ASRResult
from ....utils.async_utils import complete_in_thread, finish_cleanup
from ....utils.files.file_sync import sync_directory, sync_file
from ....utils.files.workspace_files import WorkspaceFiles

MAX_AUDIO_BYTES = 16 * 1024 * 1024
DEFAULT_AUDIO_BYTES = 10 * 1024 * 1024
_ASR_MAX_SECONDS = 150
_MAX_RECONNECT_ATTEMPTS = 3
_BILIBILI_API = "https://api.live.bilibili.com/xlive/web-room/v2/index/getRoomPlayInfo"


LiveSourceId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
LiveSegmentId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
HeaderName = Annotated[str, Field(pattern=r"\A[!#$%&'*+.^_`|~0-9A-Za-z-]+\z")]
HeaderValue = Annotated[str, Field(pattern=r"\A[^\r\n\x00]*\z")]


class StreamingLiveFrame(BaseModel):
    """A PNG with an offset from its media window's start."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    id: str = Field(pattern=r"^[0-9]{6}$")
    path: str
    offset_ms: int = Field(ge=0, strict=True)
    captured_at: AwareDatetime


class StreamingLiveAudio(BaseModel):
    """The complete normalized WAV submitted to ASR, relative to one media window."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    path: Literal["audio.wav"] = "audio.wav"
    sample_rate: Literal[16000] = 16000
    channels: Literal[1] = 1
    encoding: Literal["pcm_s16le"] = "pcm_s16le"
    start_offset_ms: int = Field(default=0, ge=0, strict=True)
    end_offset_ms: int = Field(gt=0, strict=True)


class StreamingLiveCue(BaseModel):
    """A provider-timed speech interval, in milliseconds from the saved WAV's start."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)
    text: str = Field(min_length=1)


class StreamingLiveTranscript(ASRResult):
    """A completed ASR outcome, with provider alignment retained without inventing timestamps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["transcribed", "no_speech", "no_audio", "disabled"]
    text: str = ""
    model: str = ""
    cues: list[StreamingLiveCue] = Field(default_factory=list)


class StreamingLiveSegment(BaseModel):
    """One immutable, ordered group published as one Proactive observation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal[2] = 2
    source_id: LiveSourceId
    segment_id: LiveSegmentId
    capture_session_id: LiveSegmentId
    started_at: AwareDatetime
    ended_at: AwareDatetime
    sample_fps: float = Field(gt=0)
    frames: list[StreamingLiveFrame] = Field(min_length=1)
    media_start_ms: int = Field(ge=0, strict=True)
    media_end_ms: int = Field(gt=0, strict=True)
    audio: StreamingLiveAudio | None = None
    transcript_path: Literal["transcript.json"] | None = None

    @property
    def payload_paths(self) -> tuple[str, ...]:
        """Return the complete resource evidence in publication order."""
        paths = ["segment.json", *(frame.path for frame in self.frames)]
        if self.audio is not None:
            paths.append(self.audio.path)
        if self.transcript_path is not None:
            paths.append(self.transcript_path)
        return tuple(paths)


def validate_uri(uri):
    """Accept HTTP media and supported room pages without credentials in the authority."""
    if not isinstance(uri, str) or not uri or any(character in uri for character in ("\r", "\n", "\0")):
        raise ValueError("media URI must be a non-empty HTTP(S) address")
    parsed = urlsplit(uri)
    if parsed.scheme not in {"http", "https"}:
        raise NotImplementedError("StreamingLive supports HLS/HTTP-FLV over HTTP(S)")
    if not parsed.hostname or parsed.fragment or parsed.username is not None or parsed.password is not None:
        raise ValueError("media URI requires a hostname and no fragment or userinfo")
    if parsed.port == 0:
        raise ValueError("media URI port must be positive")
    return parsed


def bilibili_room_url(url: HttpUrl) -> HttpUrl | None:
    """Normalize room and share links to the same subscription identity."""
    room = re.fullmatch(r"https?://live\.bilibili\.com/(?:blanc/)?([1-9][0-9]*)/?(?:[?#].*)?", str(url))
    return HttpUrl(f"https://live.bilibili.com/{room[1]}") if room else None


class SourceResolutionError(RuntimeError):
    """A supported live source could not supply a usable playback address."""


async def resolve_source(options: "_CaptureOptions"):
    """Resolve a supported room on every connection; direct media uses the supplied address."""
    parsed = validate_uri(options.uri)
    if parsed.hostname != "live.bilibili.com":
        return options
    page = bilibili_room_url(HttpUrl(options.uri))
    if page is None:
        raise ValueError("Bilibili live sources require a numeric room page")
    request_headers = {"User-Agent": "Mozilla/5.0", "Referer": str(page), **(options.headers or {})}
    parameters = {
        "room_id": page.path.strip("/"),
        "no_playurl": 0,
        "mask": 1,
        "qn": 0,
        "platform": "web",
        "protocol": "0,1",
        "format": "0,1,2",
        "codec": "0,1,2",
        "dolby": 5,
        "panorama": 1,
    }
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            response = await client.get(_BILIBILI_API, params=parameters, headers=request_headers)
            response.raise_for_status()
            result = response.json()
    except (httpx.HTTPError, ValueError):
        raise SourceResolutionError("Live-room media resolution failed") from None
    if not isinstance(result, dict) or result.get("code") != 0:
        raise SourceResolutionError("Live-room media resolution was rejected")
    data = result.get("data") or {}
    if data.get("live_status") in (0, 2):
        raise SourceResolutionError("Live room is not broadcasting")
    play = data.get("playurl_info") or {}
    streams = (play.get("playurl") or {}).get("stream") or []
    priorities = {("http_hls", "ts"): 0, ("http_hls", "fmp4"): 1, ("http_stream", "flv"): 2}
    candidates = {}
    for stream in streams:
        for format_info in stream.get("format", []):
            priority = priorities.get((stream.get("protocol_name"), format_info.get("format_name")))
            if priority is None:
                continue
            for codec in format_info.get("codec", []):
                if codec.get("codec_name") != "avc":
                    continue
                for server in codec.get("url_info", []):
                    address = server.get("host", "") + codec.get("base_url", "") + server.get("extra", "")
                    try:
                        validate_uri(address)
                    except (ValueError, NotImplementedError):
                        continue
                    candidates.setdefault(priority, address)
    if not candidates:
        raise SourceResolutionError("Live room supplied no supported HLS/FLV AVC media")
    return options.model_copy(update={"uri": candidates[min(candidates)], "headers": request_headers})


def _read_media(files, path: Path, limit: int) -> bytes:
    with open_media(files.checked(path)) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("StreamingLive media exceeds the byte limit")
    return data


def pcm_wav_sample_count(handle) -> int:
    """Verify complete 16 kHz mono PCM16 WAV samples and return the sample count."""
    with wave.open(handle, "rb") as recording:
        params = recording.getparams()
        if (params.nchannels, params.sampwidth, params.framerate, params.comptype) != (1, 2, 16000, "NONE"):
            raise ValueError("StreamingLive audio must be 16 kHz mono PCM16 WAV")
        count = params.nframes
        recording.setpos(max(0, count - 1))
        if not count or len(recording.readframes(1)) != 2:
            raise ValueError("StreamingLive audio requires complete non-empty WAV samples")
        return count


def _combined_usage(values):
    """Sum provider usage counters while retaining unchanged descriptive fields."""
    combined = {}
    for key in dict.fromkeys(key for value in values for key in value):
        entries = [value[key] for value in values if key in value]
        if all(type(entry) in (int, float) for entry in entries):
            combined[key] = sum(entries)
        elif all(isinstance(entry, dict) for entry in entries):
            combined[key] = _combined_usage(entries)
        elif all(entry == entries[0] for entry in entries):
            combined[key] = entries[0]
    return combined


def normalized_cues(raw, duration_ms):
    """Keep valid provider millisecond intervals; never infer timing from text length."""
    output = raw.get("output", {}) if isinstance(raw, dict) else {}
    if not isinstance(output, dict):
        return []
    sentences = output.get("sentences")
    if not isinstance(sentences, list):
        sentence = output.get("sentence")
        sentences = [sentence] if isinstance(sentence, dict) else []

    def convert(value):
        if not isinstance(value, dict):
            return None
        start, end, text = value.get("begin_time"), value.get("end_time"), value.get("text")
        if any(type(point) not in (int, float) or not math.isfinite(point) for point in (start, end)):
            return None
        if not isinstance(text, str) or not text.strip() or start < 0 or end <= start or end > duration_ms:
            return None
        start, end = round(start), round(end)
        return {"start_ms": start, "end_ms": end, "text": text} if end > start else None

    values = []
    for sentence in sentences:
        if not isinstance(sentence, dict):
            continue
        words = sentence.get("words", [])
        timed = [cue for word in words if (cue := convert(word)) is not None] if isinstance(words, list) else []
        if timed:
            values.extend(timed)
        elif (cue := convert(sentence)) is not None:
            values.append(cue)
    return sorted(
        {(value["start_ms"], value["end_ms"], value["text"]): value for value in values}.values(),
        key=lambda value: (value["start_ms"], value["end_ms"]),
    )


class _CaptureOptions(VideoCaptureOptions):
    """HTTP input, reconnect and transcription settings for a livestream."""

    input_formats = ("hls", "flv", "live_flv")
    source_id: LiveSourceId
    uri: str = Field(min_length=1, repr=False)
    reconnect_delay_seconds: float = Field(default=1, ge=0)
    headers: dict[HeaderName, HeaderValue] | None = Field(default=None, repr=False)
    max_audio_bytes: int = Field(default=DEFAULT_AUDIO_BYTES, gt=0)
    transcribe_audio: bool = True

    def input_stream_args(self):
        args = [
            "-rw_timeout",
            str(round(self.read_timeout_seconds * 1_000_000)),
            "-protocol_whitelist",
            "http,https,tcp,tls,crypto",
        ]
        if self.headers:
            args += ["-headers", "".join(f"{name}: {value}\r\n" for name, value in self.headers.items())]
        return [*args, "-i", self.uri, "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy"]


@R.register("streaming_live_step")
class StreamingLiveStep(BaseConnectorStep):
    """Publish completed windows through the configured Connector and its Runtime recipients."""

    source = "streaming_live"
    providers = {"bilibili": bilibili_room_url}
    files: WorkspaceFiles
    asr: BaseASR = Ref(BaseASR, ComponentEnum.ASR)
    connector_manager: ConnectorManager = Ref(ConnectorManager, ComponentEnum.CONNECTOR_MANAGER)

    @classmethod
    def normalize_binding(cls, binding, allowed_providers):
        """Canonicalize a room URL using the enabled providers."""
        for name in allowed_providers:
            if url := cls.providers[name](binding.url):
                return binding.model_copy(update={"url": url})
        return None

    def event_payloads(self, metadata):
        """The first payload describes the segment or the capture failure."""
        return [metadata.files[0].path]

    async def delivery_enabled(self):
        return self.connector_manager.sources[self.connector_job].enabled

    def _snapshot_source(self):
        """Freeze the room's current recipients and display name for the next window."""
        source = self.connector_manager.sources[self.connector_job]
        self.runtime_names = source.runtime_names
        self.source_ref = SourceRef(source_id=source.source_id, name=source.name, trigger_type="event")

    async def deliver_batch(self, events, batch, save):
        delivered = await super().deliver_batch(events, batch, save)
        if delivered and events[0].paths[-1].endswith("/failure.json"):
            # A recovered terminal event stops the worker just like a newly delivered one.
            self.context.response.answer["failure"] = events[0].description
            return False
        return delivered

    async def execute(self):
        options = _CaptureOptions.model_validate({**self.kwargs, **self.context.data, "source_id": self.connector_job})
        self.files = WorkspaceFiles(self.workspace_path)
        root = self.files.path(self.config_value("resource_dir"))
        if root == self.files.workspace:
            raise ValueError("resource_dir must be a workspace subdirectory")
        source = self.files.checked(root / self.source / options.source_id)
        self.require_paths(source)
        self.context.response.answer = {}
        if await self.flush_deliveries(source, directories="*"):
            async with aclosing(self._resources(options, source)) as resources:
                async for manifest in resources:
                    if not await self.deliver_resource(manifest):
                        break
        return self.context.response

    async def _resources(self, options, source):
        """Publish resource manifests; inbox failures are retried independently of media failures."""
        reconnects = 0
        while True:
            try:
                async with aclosing(self._packages(options, source)) as packages:
                    async for target, segment in packages:
                        self.connector_manager.statuses[self.connector_job].update(connected=True, last_error=None)
                        self._snapshot_source()
                        await self._publish(options, target, segment)
                        yield target / RESOURCE_METADATA_FILENAME
                        reconnects = 0
                raise MediaDisconnectedError("Live media ended")
            except Exception as exc:
                self.connector_manager.statuses[self.connector_job]["connected"] = False
                disconnected = isinstance(exc, (SourceResolutionError, MediaDisconnectedError, MediaReadTimeout))
                if disconnected and reconnects < _MAX_RECONNECT_ATTEMPTS:
                    reconnects += 1
                    await asyncio.sleep(options.reconnect_delay_seconds)
                    continue
                reason = "reconnect_exhausted" if disconnected else "processing_failed"
                target = self.files.checked(source / uuid4().hex)
                now = datetime.now(timezone.utc)
                self.require_paths(target)
                await complete_in_thread(
                    self.files.write_json,
                    target / "failure.json",
                    {"reason": reason, "error": type(exc).__name__},
                )
                metadata = ResourceMetadata(
                    dataclass=type(self).__name__,
                    source=self.source,
                    created_at=now,
                    modified_at=now,
                    description=f"Live source {options.source_id} stopped: {reason} ({type(exc).__name__}).",
                    files=[{"path": "failure.json"}],
                )
                self._snapshot_source()
                await complete_in_thread(self._save_resource, target, metadata)
                notify_overview(self)
                self.context.response.answer["failure"] = metadata.description
                yield target / RESOURCE_METADATA_FILENAME
                return

    def _save_resource(self, target, metadata):
        """Seal the collected payloads and their frozen delivery record before exposing the manifest."""
        self.require_paths(target / RESOURCE_METADATA_FILENAME, *(target / item.path for item in metadata.files))
        self.files.write_json(target / ".collection.json", {"collected_at": datetime.now(timezone.utc).isoformat()})
        if self.runtime_names:
            self.prepare_delivery(target, metadata)
        self.files.write_json(target / RESOURCE_METADATA_FILENAME, metadata.model_dump(mode="json"))

    async def _packages(self, options, source):
        """Commit the next closed window while the caller publishes the preceding one."""
        resolved = await resolve_source(options)
        files = self.files
        # pylint: disable-next=protected-access
        await complete_in_thread(lambda: files._mkdir(files.checked(source)))
        session = uuid4().hex
        async with aclosing(capture_windows(options=resolved, directory=source)) as windows:

            async def next_package():
                window = await anext(windows, None)
                if window is None:
                    return None
                return await complete_in_thread(self._commit_window, source, options, window, session)

            incoming = asyncio.create_task(next_package())
            try:
                while (package := await incoming) is not None:
                    incoming = asyncio.create_task(next_package())
                    yield package
            finally:
                incoming.cancel()
                await finish_cleanup(asyncio.gather(incoming, return_exceptions=True))

    def _commit_window(self, source, options, window, session):
        """Commit the staged originals and manifest before transcription or event publication."""
        files = self.files
        stage = files.checked(window.directory)
        target = files.checked(source / uuid4().hex)
        self.require_paths(stage, target)
        if source not in stage.parents:
            raise ValueError("Captured media must be staged inside its source directory")
        start_ms, end_ms = round(window.start_seconds * 1000), round(window.end_seconds * 1000)
        frames = [
            StreamingLiveFrame(id=Path(entry["path"]).stem, **entry)
            for entry in window.frame_entries(files, options.max_frame_bytes)
        ]
        audio = None
        path = files.checked(stage / "audio.wav")
        if path.exists():
            with open_media(path, os.O_RDWR) as handle:
                if os.fstat(handle.fileno()).st_size > min(options.max_audio_bytes, MAX_AUDIO_BYTES):
                    raise ValueError("Live audio exceeds max_audio_bytes")
                seconds = pcm_wav_sample_count(handle) / 16000
                if abs(seconds - (window.end_seconds - window.start_seconds)) > 0.002:
                    raise MediaCaptureError("Captured audio duration does not match its media window")
                audio = StreamingLiveAudio(end_offset_ms=min(round(seconds * 1000), end_ms - start_ms))
                sync_file(handle.fileno())
        segment = StreamingLiveSegment(
            source_id=options.source_id,
            segment_id=target.name,
            capture_session_id=session,
            started_at=window.started_at,
            ended_at=window.captured_at,
            media_start_ms=start_ms,
            media_end_ms=end_ms,
            sample_fps=options.sample_fps,
            frames=frames,
            audio=audio,
            transcript_path="transcript.json",
        )
        sync_directory(files.checked(stage / "frames"))
        files.write_json(stage / "segment.json", segment.model_dump(mode="json"))
        stage.rename(target)
        sync_directory(source)
        return target, segment

    async def _transcribe_audio(self, audio, duration_ms):
        """Recognize exact WAV sample slices, then return one source-window transcript."""
        with wave.open(BytesIO(audio), "rb") as recording:
            frame_limit = recording.getframerate() * _ASR_MAX_SECONDS
            if recording.getnframes() <= frame_limit:
                result = await self.asr.transcribe(audio, audio_format="wav", sample_rate=16000)
                payload = result.model_dump()
                if not result.text.strip():
                    payload["text"] = ""
                    return StreamingLiveTranscript(status="no_speech", **payload)
                return StreamingLiveTranscript(
                    status="transcribed",
                    cues=normalized_cues(result.raw, duration_ms),
                    **payload,
                )
            # Distribute the samples evenly so a GOP overrun does not create a millisecond tail request.
            count = (recording.getnframes() + frame_limit - 1) // frame_limit
            frame_limit = (recording.getnframes() + count - 1) // count
            chunks, cues = [], []
            while recording.tell() < recording.getnframes():
                offset_ms = round(recording.tell() * 1000 / recording.getframerate())
                samples = recording.readframes(frame_limit)
                encoded = BytesIO()
                with wave.open(encoded, "wb") as part:
                    part.setparams(recording.getparams())
                    part.writeframes(samples)
                length_ms = len(samples) * 1000 / 32000
                result = await self.asr.transcribe(encoded.getvalue(), audio_format="wav", sample_rate=16000)
                chunks.append({"start_ms": offset_ms, "end_ms": offset_ms + round(length_ms), **result.model_dump()})
                if result.text.strip():
                    for cue in normalized_cues(result.raw, min(length_ms, duration_ms - offset_ms)):
                        cues.append(
                            {**cue, "start_ms": cue["start_ms"] + offset_ms, "end_ms": cue["end_ms"] + offset_ms},
                        )
        text = "\n".join(chunk["text"] for chunk in chunks if chunk["text"].strip())
        return StreamingLiveTranscript(
            status="transcribed" if text else "no_speech",
            text=text,
            model=chunks[0]["model"],
            usage=_combined_usage([chunk["usage"] for chunk in chunks]),
            raw={"chunks": chunks},
            cues=cues,
        )

    async def _publish(self, options, target, segment):
        """Complete the resource before submitting its ordinary observation event."""
        files = self.files
        try:
            if segment.audio is None:
                transcript = StreamingLiveTranscript(status="no_audio")
            elif not options.transcribe_audio:
                transcript = StreamingLiveTranscript(status="disabled")
            else:
                path = target / segment.audio.path
                limit = min(options.max_audio_bytes, MAX_AUDIO_BYTES)
                audio = await complete_in_thread(_read_media, files, path, limit)
                duration_ms = segment.audio.end_offset_ms - segment.audio.start_offset_ms
                transcript = await self._transcribe_audio(audio, duration_ms)
            await complete_in_thread(files.write_json, target / segment.transcript_path, transcript.model_dump())
        except Exception as exc:
            # Keep captured evidence; an incomplete package is never published as an event.
            await complete_in_thread(
                files.write_json,
                target / "failure.json",
                {"stage": "transcribe", "error": type(exc).__name__},
            )
            raise

        metadata = ResourceMetadata(
            dataclass=type(self).__name__,
            source=self.source,
            created_at=segment.started_at,
            modified_at=segment.ended_at,
            description=(
                f"Live source {segment.source_id}; media window {segment.media_start_ms}–{segment.media_end_ms}ms. "
                "See segment.json for sampled frames, audio and transcript. "
                "Speech timestamps are relative to the audio."
            ),
            files=[{"path": path} for path in segment.payload_paths],
        )
        await complete_in_thread(self._save_resource, target, metadata)
        notify_overview(self)
